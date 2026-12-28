"""PyTorch integration for Triton launchers with explicit derivative rules."""

import inspect
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from functools import partial, wraps
from itertools import count

import torch
from triton.runtime.autotuner import Autotuner, Heuristics

from ._autodiff import (
    Const, Duplicated, DuplicatedNoNeed, SavedOutput, _AutodiffKernel, _InferredOutput, _RequiredPrimal,
    _REVERSE_MODE, _ZeroedInput,
)


_op_ids = count()


def _bind_placeholders(bind_args, inputs, outputs, dinputs, doutputs):
    # autograd retains inputs and metadata only. The output placeholders
    # provided to a VJP have never been filled by a forward launch.
    args = tuple(bind_args(inputs, outputs, dinputs, doutputs))
    if any(isinstance(arg, SavedOutput) for arg in args):
        raise TypeError("SavedOutput requires a direct VTC launch with real forward outputs")
    return args


def _bind_unused_outputs(kernel, bind_args, inputs, dinputs, doutputs):
    """Recognize direct output/seed pairs in a VTC reverse launch."""
    while isinstance(kernel, Heuristics):
        kernel = kernel.fn
    if (not isinstance(kernel, _AutodiffKernel) or kernel._mode != _REVERSE_MODE
            or kernel._configured_arg_activities is not None):
        return None

    # Use the contiguous seeds for output metadata while binding. Only
    # direct pairs can be replaced with disjoint placeholders at launch.
    outputs = tuple(dy.detach() for dy in doutputs)
    pending = {id(y): dy for y, dy in zip(outputs, doutputs)}
    known = {id(x) for x in (*inputs, *dinputs)}
    # These are the private zeros_like buffers created by derivative().
    # A raw Duplicated argument can instead carry a prior contribution.
    fresh = {id(dx): x for x, dx in zip(inputs, dinputs) if dx is not None}
    args = []
    for arg in _bind_placeholders(bind_args, inputs, outputs, dinputs, doutputs):
        if type(arg) in (Duplicated, DuplicatedNoNeed) and id(arg.val) in pending:
            if arg.dval is not pending.pop(id(arg.val)):
                return None
            # Explicit DuplicatedNoNeed keeps the ordinary seed-clearing rule.
            args.append(_InferredOutput(arg.val, arg.dval, borrow_seed=type(arg) is Duplicated))
            continue
        values = ((arg.val, arg.dval) if isinstance(arg, Duplicated) else
                  (arg.val,) if isinstance(arg, Const) else (arg,))
        # Views, repeated outputs and custom buffers require real scratch.
        if any(isinstance(x, torch.Tensor) and id(x) not in known for x in values):
            return None
        if (type(arg) is Duplicated and fresh.get(id(arg.dval)) is arg.val
                and isinstance(arg.val, torch.Tensor) and torch.version.cuda is not None
                and arg.val.dtype in (torch.bfloat16, torch.float16, torch.float32)):
            arg = _ZeroedInput(arg.val, arg.dval)
        args.append(arg)
    return None if pending else args


def autograd(launcher=None, *, grid: Iterable[int] | Callable[..., Iterable[int]], vjp, jvp=None):
    """Attach positional (derivative_kernel, bind_args) rules to a functional launcher.

    grid is a tuple or a function of the launcher's arguments. Each binder receives
    (inputs, outputs, dinputs, doutputs) and returns arguments in kernel order.
    The binder must be pure. Use output buffers only for metadata and binding.
    A VTC reverse rule can omit scratch and primal stores for write-only
    outputs bound as Duplicated(outputs[i], doutputs[i]). If the compiled
    derivative only reads the seed, VTC can borrow a disjoint cotangent.
    For CUDA tiles, the derivative can store directly into fresh
    input gradients when it proves a unique writer for each element.
    Inputs include scalar parameters and defaults, in signature order. Inactive
    integer and scalar inputs have None shadows. Tensor inputs must be contiguous,
    real, read-only and on the same device. Each output is a fresh contiguous
    floating-point buffer fully initialized by the kernel. Return one or a tuple.
    Apply differentiable PyTorch preprocessing before calling the decorated function.
    """
    if launcher is None:
        return partial(autograd, grid=grid, vjp=vjp, jvp=jvp)

    # The helper retains only output metadata and supplies empty buffers.
    for rule in (vjp, jvp):
        if rule is None:
            continue
        kernel, _ = rule
        while isinstance(kernel, (Autotuner, Heuristics)):
            kernel = kernel.fn
        if isinstance(kernel, _AutodiffKernel) and kernel._opt.saved_outputs:
            raise TypeError("saved_output_args requires a direct VTC launch with real forward outputs")

    signature = inspect.signature(launcher)
    if not callable(grid):
        grid = tuple(grid)
    name = f"{launcher.__name__}_{next(_op_ids)}"
    schema = ("(bool forward_mode, Tensor[] xs, Tensor[] ys, Tensor[] directions, "
              "int[] positions, Scalar[] numbers, Any[] other, SymInt[] grid) -> Tensor[]")

    @torch.library.custom_op("vtc::" + name, mutates_args=(), schema=schema)
    def derivative(forward_mode, xs, ys, directions, positions, numbers, other, grid):
        rule = jvp if forward_mode else vjp
        if rule is None:
            raise RuntimeError("a JVP rule is required for forward mode")
        kernel, bind_args = rule
        inputs = [None] * len(positions)
        for pos, value in zip(positions, (*xs, *numbers, *other)):
            inputs[pos] = value
        dinputs: list[torch.Tensor | None] = [None] * len(inputs)
        tangents = iter(directions)
        grads = []
        for pos, x in zip(positions, xs):
            if x.is_floating_point():
                dx = next(tangents).contiguous() if forward_mode else torch.zeros_like(x)
                dinputs[pos] = dx
                grads.append(dx)

        with torch.accelerator.device_index(ys[0].device.index):
            if forward_mode:
                doutputs = tuple(torch.zeros_like(y, memory_format=torch.contiguous_format) for y in ys)
            else:
                # The caller owns these cotangents. Only pass one through to
                # the kernel when VTC verifies it is read-only before launch.
                doutputs = tuple(dy.resolve_neg().contiguous() for dy in ys)
                inferred = _bind_unused_outputs(kernel, bind_args, tuple(inputs), tuple(dinputs), doutputs)
                if inferred is not None:
                    try:
                        kernel[tuple(grid)](*inferred)
                        return grads
                    except _RequiredPrimal:
                        # No kernel launched. Retry with ordinary output storage.
                        pass
                doutputs = tuple(dy.clone(memory_format=torch.contiguous_format) for dy in ys)
            outputs = tuple(torch.empty_like(y, memory_format=torch.contiguous_format) for y in ys)
            args = _bind_placeholders(bind_args, tuple(inputs), outputs, tuple(dinputs), doutputs)
            kernel[tuple(grid)](*args)
        return list(doutputs) if forward_mode else grads

    @derivative.register_fake
    def fake(forward_mode, xs, ys, directions, positions, numbers, other, grid):
        return [torch.empty_like(x) for x in (ys if forward_mode else xs) if x.is_floating_point()]

    class KernelFunction(torch.autograd.Function):
        @staticmethod
        def forward(keywords, launch_grid, *values):
            positional = len(values) - len(keywords)
            tensors = [x for x in values if isinstance(x, torch.Tensor)]
            device = tensors[0].device if tensors else None
            if any(not x.is_contiguous() or x.is_complex() for x in tensors):
                raise ValueError("kernel inputs must be contiguous real tensors")
            if any(x.device != device for x in tensors):
                raise ValueError("kernel inputs must be on the same device")
            # Inductor selects the launch device for captured Triton kernels.
            guard = (nullcontext() if torch.compiler.is_compiling() or device is None
                     else torch.accelerator.device_index(device.index))
            with guard:
                result = launcher(*values[:positional], **dict(zip(keywords, values[positional:])))
            outputs = result if isinstance(result, tuple) else (result,)
            if not outputs or any(not isinstance(y, torch.Tensor) or not y.is_floating_point()
                                  or not y.is_contiguous() for y in outputs):
                raise ValueError("return a contiguous floating-point tensor or a tuple of them")
            if any(y._base is not None or any(y is x for x in tensors)
                   or any(y is z for z in outputs[:i]) for i, y in enumerate(outputs)):
                raise ValueError("return fresh output buffers")
            output_device = outputs[0].device if device is None else device
            if any(y.device != output_device for y in outputs):
                raise ValueError("kernel buffers must be on the same device")
            return result

        @staticmethod
        def setup_context(ctx, inputs, output):
            _, launch_grid, *values = inputs
            tensors = {i: v for i, v in enumerate(values) if isinstance(v, torch.Tensor)}
            numbers = {i: v for i, v in enumerate(values) if isinstance(v, (int, float))}
            other = {i: v for i, v in enumerate(values) if i not in tensors and i not in numbers}
            if any(v is not None and not isinstance(v, str) for v in other.values()):
                raise TypeError("launcher inputs must be tensors, scalar numbers, strings, or None")
            # Keep symbolic sizes/scalars in Scalar[] for torch.compile.
            ctx.positions = tuple(tensors)
            ctx.plan = ((*tensors, *numbers, *other), tuple(numbers.values()), tuple(other.values()), launch_grid)
            xs = tuple(tensors.values())
            ctx.save_for_backward(*xs)
            if jvp is not None:
                ctx.single = isinstance(output, torch.Tensor)
                ctx.save_for_forward(*xs, *((output,) if ctx.single else output))

        @staticmethod
        def backward(ctx, *grad_outputs):
            xs = ctx.saved_tensors
            grads = iter(getattr(torch.ops.vtc, name)(
                False, xs, grad_outputs, [], *ctx.plan))
            result = [None] * len(ctx.plan[0])
            for i, x in zip(ctx.positions, xs):
                if x.is_floating_point():
                    result[i] = next(grads)
            return None, None, *result

    if jvp is not None:
        def apply_jvp(ctx, _keywords, _grid, *tangents):
            n = len(ctx.positions)
            xs, ys = ctx.saved_tensors[:n], ctx.saved_tensors[n:]
            directions = [tangents[i] if tangents[i] is not None else torch.zeros_like(x)
                          for i, x in zip(ctx.positions, xs) if x.is_floating_point()]
            dys = derivative(True, xs, ys, directions, *ctx.plan)
            return dys[0] if ctx.single else tuple(dys)

        KernelFunction.jvp = staticmethod(apply_jvp)

    @wraps(launcher)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        launch_grid = grid(*args, **kwargs) if callable(grid) else grid
        return KernelFunction.apply(tuple(bound.kwargs), tuple(launch_grid), *bound.args, *bound.kwargs.values())

    return wrapped
