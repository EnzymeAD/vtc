import time

import torch


def assert_close(label, actual, expected, *, atol, rtol=0.0):
    actual_f = actual.detach().float()
    expected_f = expected.detach().float()
    max_abs = (actual_f - expected_f).abs().max().item()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    print(f"  {label}: max_abs={max_abs:.6g}")


def check_ir(compiled, function_name, required=()):
    ttir = compiled.asm["ttir"]
    derivative_name = f"fwddiffe{function_name}"
    if derivative_name not in ttir:
        raise AssertionError(f"missing @{derivative_name} in differentiated TTIR")
    for text in required:
        if text not in ttir:
            raise AssertionError(f"missing {text!r} in differentiated TTIR for {function_name}")
    print(f"  TTIR: @{derivative_name}, {len(ttir)} bytes")


def run(name, benchmark):
    import argparse

    parser = argparse.ArgumentParser(description=f"{name} forward-mode benchmark and TTIR export")
    parser.add_argument("--save-ttir", metavar="FILENAME.mlir", help="print and save TTIR instead of running the GPU benchmark")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--primal-only", action="store_true", help="export only primal functions")
    modes.add_argument("--primal-and-derivative", action="store_true", help="export primal and derivative functions (default)")
    parser.add_argument("--ttir-arch", type=int, metavar="SM", help="override CUDA architecture for TTIR export (default: active GPU)")
    args = parser.parse_args()
    if (args.primal_only or args.primal_and_derivative) and not args.save_ttir:
        parser.error("TTIR selection options require --save-ttir")
    if args.save_ttir:
        args.modules = []
        benchmark(export=args)
        save_ttir(args.modules, args.save_ttir)
        return
    print(f"=== {name} ===")
    start = time.perf_counter()
    benchmark()
    print(f"PASS {name} ({time.perf_counter() - start:.2f}s)")


def launch_forward(kernel, grid, export, *args, **kwargs):
    """Run the benchmark, or collect optimized TTIR without launching a GPU kernel."""
    import vtc

    if export is None:
        return vtc.fwddiff(kernel)[grid](*args, **kwargs)

    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler.compiler import make_backend
    from vtc._autodiff import _DiffSpec, _differentiate_ttir_module
    from triton.runtime.driver import driver
    from triton.runtime.jit import create_function_from_signature

    diff = vtc.fwddiff(kernel)
    compile_args, compile_kwargs, _, _, names, activities = diff._flatten_args(args, kwargs)
    target = driver.active.get_current_target()
    if export.ttir_arch is not None:
        if target.backend != "cuda":
            raise ValueError("--ttir-arch requires an active CUDA GPU")
        target = GPUTarget(target.backend, export.ttir_arch, target.warp_size)
    backend = make_backend(target)
    # Reuse the runtime binder for constexpr, scalar, and alignment specialization.
    binder = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specialization, launch_options = binder(*compile_args, **compile_kwargs)
    options, signature, constants, attrs = kernel._pack_args(backend, launch_options, bound, specialization, None)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(kernel, signature, constants, attrs)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    stages = {}
    backend.add_stages(stages, options, source.language)
    module = stages["ttir"](module, {})
    export.modules.append(module.str_nodebug())
    if not export.primal_only:
        spec = _DiffSpec("ForwardMode", names, activities,
                         tuple(name for name in names if signature[name] != "constexpr"), "", None, False)
        derivative = _differentiate_ttir_module(module, spec)
        export.modules.append(derivative.str_nodebug())


def save_ttir(modules, filename):
    """Print and save collected primal/derivative TTIR in one verified module."""
    import tempfile
    from pathlib import Path
    from triton._C.libtriton import ir
    from vtc._autodiff import _module_body

    # Inputs are printed without debug locations, so location aliases cannot collide.
    text = "module {\n" + "\n".join(_module_body(module).strip("\n") for module in modules) + "\n}\n"
    context = ir.context()
    ir.load_dialects(context)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir") as temporary:
        temporary.write(text)
        temporary.flush()
        module = ir.parse_mlir_module(temporary.name, context)
        if not module.verify():
            raise RuntimeError("Exported TTIR module failed verification")
        text = module.str_nodebug() + "\n"
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text, end="")
    print(f"Saved TTIR to {path}")
