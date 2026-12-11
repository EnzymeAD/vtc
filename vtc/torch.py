"""PyTorch integration for functional, single-launch Triton kernels."""

import __future__
import ast
import inspect
from functools import partial, wraps
from itertools import count
from textwrap import dedent
from types import FunctionType

import torch
from triton.runtime.jit import JITFunction

from ._autodiff import Const, Duplicated, autodiff, fwddiff


_op_ids = count()


def _launch_plan(launcher):
    """Bind direct Triton launches to a per-call recorder in a private copy of the launcher."""
    try:
        lines, first_line = inspect.getsourcelines(launcher)
    except OSError as exc:
        raise ValueError("vtc.torch.autograd requires a launcher with inspectable Python source") from exc
    fn = ast.parse(dedent("".join(lines))).body[0]
    fn.decorator_list = []
    scope = inspect.getclosurevars(launcher)
    bindings = {**scope.globals, **scope.nonlocals}
    code = launcher.__code__
    capture = "_vtc_record"
    while capture in (*code.co_varnames, *code.co_names, *code.co_freevars, *code.co_cellvars):
        capture += "_"
    fn.args.posonlyargs.insert(0, ast.arg(capture))
    kernels = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            continue
        path = ast.unparse(node.func.value).split(".")
        kernel = bindings.get(path[0])
        for attr in path[1:]:
            kernel = getattr(kernel, attr, None)
        if isinstance(kernel, JITFunction):
            kernels.add(kernel)
            node.func = ast.copy_location(
                ast.Call(ast.Name(capture, ast.Load()), [node.func.slice], []), node.func
            )
    if len(kernels) != 1:
        raise ValueError("the launcher must call one named @triton.jit kernel directly")

    # Compile inside the original lexical scope and reuse its live closure cells.
    cells = dict(zip(launcher.__code__.co_freevars, launcher.__closure__ or ()))
    outer = ast.parse("def scope(): pass").body[0]
    outer.args.args = [ast.arg(name) for name in cells]
    outer.body = [fn]
    tree = ast.fix_missing_locations(ast.Module([outer], type_ignores=[]))
    ast.increment_lineno(tree, first_line - 1)
    flags = code.co_flags & __future__.annotations.compiler_flag
    module = compile(tree, code.co_filename, "exec", flags=flags, dont_inherit=True)
    scope_code = next(c for c in module.co_consts if inspect.iscode(c))
    plan_code = next(c for c in scope_code.co_consts if inspect.iscode(c) and c.co_name == fn.name)
    prepare = FunctionType(plan_code, launcher.__globals__, fn.name, launcher.__defaults__,
                           tuple(cells[name] for name in plan_code.co_freevars))
    prepare.__kwdefaults__ = launcher.__kwdefaults__
    return kernels.pop(), prepare


def autograd(launcher=None, *, jvp=False):
    """Decorate a Python function that directly launches one named Triton kernel.

    Launch once and return the fresh contiguous floating-point output buffer
    fully initialized by that launch. Kernel tensor inputs must be contiguous,
    real and read-only. Floating-point pointers are active; integer pointers
    are constant. Use scalar values for launch options and kernel parameters.
    Ordinary tensor operations preparing those inputs are differentiated by PyTorch.
    Set jvp=True to generate a forward-mode rule in addition to the backward rule.
    """
    if launcher is None:
        return partial(autograd, jvp=jvp)

    kernel, launch_plan = _launch_plan(launcher)
    arg_names = tuple(kernel.arg_names)
    defaults = {p.name: p.default for p in kernel.signature.parameters.values()
                if p.default is not inspect.Parameter.empty}
    reverse = autodiff(kernel)
    base = f"{kernel.__name__}_{next(_op_ids)}"
    forward_ad = fwddiff(kernel) if jvp else None
    schema = ("(str mode, Tensor[] xs, Tensor[] directions, str[] names, str out, SymInt[] grid, "
              "str[] keys, Scalar[] numbers, Any[] other, SymInt[] shape, ScalarType dtype, Device device) -> Tensor[]")

    @torch.library.custom_op("vtc::" + base, mutates_args=(), schema=schema)
    def run(mode, xs, directions, names, out, grid, keys, numbers, other, shape, dtype, device):
        args = dict(zip(keys, [*numbers, *other]))
        y = torch.empty(shape, dtype=dtype, device=device)
        if mode == "primal":
            args.update(zip(names, xs))
            args[out] = y
            op, result = kernel, [y]
        else:
            tangents = iter(directions)
            grads = []
            for name, x in zip(names, xs):
                if x.is_floating_point():
                    dx = next(tangents).contiguous() if mode == "jvp" else torch.zeros_like(x)
                    args[name] = Duplicated(x, dx)
                    grads.append(dx)
                else:
                    args[name] = Const(x)
            if mode == "jvp":
                dy = torch.empty_like(y)
                op, result = forward_ad, [dy]
            else:
                # Combined reverse consumes its seed. Preserve the caller's cotangent.
                dy = directions[0].clone(memory_format=torch.contiguous_format)
                op, result = reverse, grads
            args[out] = Duplicated(y, dy)
        with torch.accelerator.device_index(device.index):
            op[tuple(grid)](**args)
        return result

    @run.register_fake
    def fake(mode, xs, directions, names, out, grid, keys, numbers, other, shape, dtype, device):
        if mode == "vjp":
            return [torch.empty_like(x) for x in xs if x.is_floating_point()]
        return [torch.empty(shape, dtype=dtype, device=device)]

    class KernelFunction(torch.autograd.Function):
        @staticmethod
        def forward(plan, *xs):
            return getattr(torch.ops.vtc, base)("primal", list(xs), [], *plan)[0]

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.plan, *xs = inputs
            ctx.save_for_backward(*xs)
            if jvp:
                ctx.save_for_forward(*xs)

        @staticmethod
        def backward(ctx, grad_y):
            xs = ctx.saved_tensors
            grads = iter(getattr(torch.ops.vtc, base)("vjp", list(xs), [grad_y], *ctx.plan))
            return (None, *(next(grads) if x.is_floating_point() else None for x in xs))

    if jvp:
        def apply_jvp(ctx, _plan_tangent, *tangents):
            xs = ctx.saved_tensors
            active = [t if t is not None else torch.zeros_like(x)
                      for x, t in zip(xs, tangents) if x.is_floating_point()]
            return run("jvp", list(xs), active, *ctx.plan)[0]

        KernelFunction.jvp = staticmethod(apply_jvp)

    def prepare(args, kwargs):
        calls = []

        def record(grid):
            def bind(*positional, **options):
                if len(positional) > len(arg_names) or any(k in options for k in arg_names[:len(positional)]):
                    raise TypeError("invalid positional or duplicate kernel arguments")
                arguments = {**dict(zip(arg_names, positional)), **options}
                shape = grid({**defaults, **arguments}) if callable(grid) else grid
                calls.append((tuple(shape), arguments))
            return bind

        y = launch_plan(record, *args, **kwargs)
        if len(calls) != 1:
            raise ValueError("vtc.torch.autograd expects exactly one kernel launch per call")
        grid, arguments = calls[0]
        if not isinstance(y, torch.Tensor) or not y.is_floating_point() or not y.is_contiguous():
            raise ValueError("return one fresh contiguous floating-point kernel output")
        outputs = [name for name, value in arguments.items() if value is y]
        if len(outputs) != 1 or any(x is y for x in (*args, *kwargs.values())) or y._base is not None:
            raise ValueError("return the fresh output buffer passed to exactly one kernel argument")
        out, = outputs
        tensors = {k: v for k, v in arguments.items() if isinstance(v, torch.Tensor) and k != out}
        if any(not x.is_contiguous() or x.is_complex() for x in tensors.values()):
            raise ValueError("kernel inputs must be contiguous real tensors")
        constants = {k: v for k, v in arguments.items() if not isinstance(v, torch.Tensor)}
        if any(v is not None and not isinstance(v, (int, float, bool, str)) for v in constants.values()):
            raise TypeError("non-tensor launch arguments must be scalar numbers, strings, or None")
        if any(x.device != y.device for x in tensors.values()):
            raise ValueError("all kernel buffers must be on the same device")
        # A Scalar[] schema preserves symbolic sizes and scalar parameters under Dynamo.
        numbers = {k: v for k, v in constants.items() if isinstance(v, (int, float))}
        other = {k: v for k, v in constants.items() if k not in numbers}
        plan = (tuple(tensors), out, grid, (*numbers, *other), tuple(numbers.values()),
                tuple(other.values()), tuple(y.shape), y.dtype, y.device)
        return plan, tuple(tensors.values())

    @wraps(launcher)
    def wrapped(*args, **kwargs):
        plan, xs = prepare(args, kwargs)
        return KernelFunction.apply(plan, *xs)

    return wrapped
