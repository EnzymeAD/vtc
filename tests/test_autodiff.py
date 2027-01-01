from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_cuda
from triton.language.extra.libdevice import rsqrt

import vtc
from vtc._autodiff import (
    Const,
    Duplicated,
    DuplicatedNoNeed,
    _AutodiffKernel,
    _DiffSpec,
    _GradientGrid,
    _TritonOpt,
    _autodiff_pipeline,
    _build_enzyme_module,
    _enzyme_version,
    _load_enzyme,
    _noalias_args,
    _pipeline_cache_key,
    _scratch_allocator,
    autodiff,
    fwddiff,
)


@pytest.fixture
def fresh_triton_cache(tmp_path):
    with triton.knobs.cache.scope(), triton.knobs.runtime.scope():
        triton.knobs.cache.dir = str(tmp_path)
        yield


def _has_enzyme():
    try:
        _load_enzyme()
    except RuntimeError:
        return False
    return True


def test_public_api():
    assert vtc.autodiff is autodiff
    assert vtc.fwddiff is fwddiff
    assert vtc.Const is Const
    assert vtc.Duplicated is Duplicated
    assert vtc.DuplicatedNoNeed is DuplicatedNoNeed


@pytest.mark.parametrize("decorate, expected_mode, tensor_shape", [
    (autodiff, "ReverseModeCombined", None),
    (autodiff(), "ReverseModeCombined", None),
    (fwddiff, "ForwardMode", None),
    (fwddiff(tensor_shape=128), "ForwardMode", (128, )),
])
def test_autodiff_decorators(decorate, expected_mode, tensor_shape):

    @decorate
    @triton.jit
    def kernel(x):
        pass

    assert kernel._mode == expected_mode
    assert kernel._tensor_shape == tensor_shape
    assert isinstance(kernel.primal, triton.JITFunction)


@pytest.mark.parametrize("mode", ["forward", "fwd", "reverse", "rev", "ReverseMode", "invalid"])
def test_autodiff_rejects_mode_aliases(mode):

    @triton.jit
    def kernel(x):
        pass

    with pytest.raises(ValueError, match="Use 'ForwardMode' or 'ReverseModeCombined'"):
        autodiff(kernel, mode=mode)


@pytest.mark.parametrize("pipeline", ["", "canonicalize", "enzyme-wrap{...},enzyme-wrap{...}"])
def test_autodiff_requires_one_wrap_in_custom_pipeline(pipeline):
    @triton.jit
    def kernel(x):
        pass

    with pytest.raises(ValueError, match="exactly one enzyme-wrap"):
        autodiff(kernel, pass_pipeline=pipeline)


@pytest.mark.parametrize("differentiate", [autodiff, fwddiff])
def test_strong_zero_is_opt_in(differentiate):
    @triton.jit
    def kernel(x):
        pass

    with pytest.raises(TypeError, match="strong_zero"):
        differentiate(kernel, strong_zero="false")
    default = differentiate(kernel)
    strong = differentiate(kernel, strong_zero=True)
    spec = _DiffSpec(default._mode, ("x",), ("enzyme_dup",), ("x",), "test-version",
                     (64,), False, strong_zero=default._strong_zero)
    enabled = replace(spec, strong_zero=strong._strong_zero)
    assert _pipeline_cache_key(spec) != _pipeline_cache_key(enabled)

    def options(s):
        ttir = "module { tt.func public @kernel(%x: !tt.ptr<f32>) { tt.return } }"
        return _build_enzyme_module(ttir, "kernel", ("*f32",), s, s.arg_activities)[1]

    assert "strongZero" not in options(spec)
    assert options(enabled) == options(spec) + " strongZero=true"


def test_reverse_optimization_options(monkeypatch):
    @triton.jit
    def kernel(X, BLOCK: tl.constexpr, scale, K, V, O):
        pass

    diff = autodiff(kernel, fast_math=True)
    activities = ("enzyme_dupnoneed", "enzyme_const", "enzyme_const", "enzyme_const", "enzyme_dup", "enzyme_dup")
    spec = _DiffSpec(diff._mode, tuple(kernel.arg_names), activities, ("X", "scale", "K", "V", "O"),
                     "test-version", None, False, opt=diff._opt)
    signature = ("*fp32", "fp32", "*fp32", "*fp32", "*fp32")
    runtime = (activities[0], *activities[2:])
    # Specialization drops BLOCK. Only X, V and O have shadows.
    assert spec.pipeline("revdiffespecialized", signature, runtime) == (
        "enzyme-triton-opt{detach-softmax-shift=true detach-attention-shift=true polynomial-output-args=0},"
        "enzyme-wrap{...},canonicalize,"
        "remove-unnecessary-enzyme-ops,canonicalize,"
        "enzyme-triton-opt{function=revdiffespecialized roll-fp32-dots=true cache-primal-exp=true "
        "fold-zero-sum-projections=true reassociate-gradient-products=true tensor-core-reduce=true},"
        "lower-enzyme-triton,canonicalize")
    inferred = replace(spec, opt=replace(spec.opt, noalias_args=(3, 4)))
    pre, post = inferred.pipeline("revdiffespecialized", signature, runtime).split("enzyme-wrap{...}")
    assert pre == "enzyme-triton-opt{detach-softmax-shift=true detach-attention-shift=true polynomial-output-args=0},"
    assert "polynomial-output-args" not in replace(spec, strong_zero=True).pipeline(
        "revdiffespecialized", signature, runtime)
    # The two outputs here follow a constexpr and a passive pointer.
    other = ("enzyme_dup", "enzyme_const", "enzyme_const", "enzyme_dupnoneed", "enzyme_dupnoneed")
    pipeline = replace(spec, arg_activities=(other[0], "enzyme_const", *other[1:])).pipeline(
        "revdiffespecialized", signature, other)
    assert "polynomial-output-args=3,4" in pipeline.split("enzyme-wrap")[0]
    assert post == (
        ",canonicalize,remove-unnecessary-enzyme-ops,canonicalize,"
        "enzyme-triton-opt{function=revdiffespecialized noalias-args=3,4 roll-fp32-dots=true "
        "cache-primal-exp=true fold-zero-sum-projections=true reassociate-gradient-products=true "
        "tensor-core-reduce=true},"
        "lower-enzyme-triton,canonicalize")
    assert _pipeline_cache_key(spec) != _pipeline_cache_key(inferred)

    grid = _GradientGrid((1, 5, 7), (), (32, 1, 1))
    with monkeypatch.context() as patch:
        patch.setattr(vtc._autodiff, "_differentiate_ttir_module", lambda mod, active: active)
        patch.setattr(vtc._autodiff, "_record_output_uses", lambda *_: None)
        for fast_math in (False, True):
            opt = replace(spec.opt, fast_math=fast_math, gradient_grid=grid)
            hook = vtc._autodiff._compose_pipeline_hook(None, replace(spec, opt=opt))
            for depth in (1, 5):
                stages = {"ttir": lambda src, metadata: src}
                hook(None, stages, SimpleNamespace(num_stages=depth), None, None)
                active = stages["ttir"]("primal", {})
                pre, post = active.pipeline("revdiffespecialized", signature, runtime).split("enzyme-wrap{...}")
                assert ("detach-attention-shift=true" in pre) == fast_math
                assert ("polynomial-output-args=0" in pre) == fast_math
                assert "polynomial-output-args" not in post
                assert "schedule-loop-loads" not in pre
                assert "narrow-carried-dot-inputs" not in pre
                assert "narrow-paired-dot-inputs" not in pre
                assert "narrow-negated-dot-inputs" not in pre
                assert ("narrow-carried-dot-inputs=true" in post) == fast_math
                assert ("narrow-paired-dot-inputs=true" in post) == fast_math
                assert ("widen-gradient-sums=true" in post) == fast_math
                assert ("reduce-uniform-atomics=true" in post) == fast_math
                assert ("roll-fp32-dots=true" in post) == fast_math
                assert ("cache-primal-exp=true" in post) == fast_math
                assert ("fold-zero-sum-projections=true" in post) == fast_math
                assert ("reassociate-gradient-products=true" in post) == fast_math
                assert ("narrow-negated-dot-inputs=true" in post) == fast_math
                assert (f"schedule-loop-loads={depth}" in post) == fast_math

    assert _pipeline_cache_key(spec) != _pipeline_cache_key(replace(spec, opt=_TritonOpt()))

    optimized = []
    monkeypatch.setattr(vtc._autodiff, "_optimize_ttir", optimized.append)
    monkeypatch.setattr(vtc._autodiff, "_run_enzyme", lambda primal, spec: "derivative")
    vtc._autodiff._differentiate_ttir_module("primal", spec)
    assert optimized == ["primal", "derivative"]
    optimized.clear()
    explicit = replace(spec, opt=_TritonOpt(), pass_pipeline="enzyme-wrap{...}")
    vtc._autodiff._differentiate_ttir_module("primal", explicit)
    assert optimized == []


def test_negated_dot_shared_memory(monkeypatch):
    @triton.jit
    def kernel(X):
        pass

    diff = autodiff(kernel, fast_math=True)
    opt = replace(diff._opt, gradient_grid=_GradientGrid((1,), (), (2, 1, 1)))
    spec = _DiffSpec(diff._mode, ("X",), ("enzyme_dup",), ("X",), "test-version", None, False, opt=opt)
    smaller = replace(spec, opt=replace(opt, narrow_negated_dot_inputs=False))
    assert _pipeline_cache_key(smaller) != _pipeline_cache_key(spec)
    post = smaller.pipeline("rev", ("*fp32",), spec.arg_activities)
    assert "narrow-carried-dot-inputs=true" in post and "narrow-negated-dot-inputs" not in post

    monkeypatch.setattr("triton.compiler.compiler.max_shared_mem", lambda device: 99 * 1024)
    fits = SimpleNamespace(metadata=SimpleNamespace(shared=99 * 1024))
    large = SimpleNamespace(metadata=SimpleNamespace(shared=104 * 1024))
    small = SimpleNamespace(metadata=SimpleNamespace(shared=80 * 1024))
    variants = []

    def compile_kernel(*, grid, warmup):
        assert warmup
        variants.append(triton.knobs.runtime.add_stages_inspection_hook())
        return small if variants[-1] == _pipeline_cache_key(smaller) else (fits if grid == (1,) else large)

    monkeypatch.setattr(kernel, "run", compile_kernel)
    assert diff._compile_derivative(spec, 0, (1,), (), {}) is fits
    for _ in range(2):
        assert diff._compile_derivative(spec, 0, (2,), (), {}) is small
    assert variants == [_pipeline_cache_key(s) for s in (spec, spec, smaller, spec)]


def test_forward_optimization_options():
    @triton.jit
    def kernel(X):
        pass

    diff = fwddiff(kernel, fast_math=True)
    spec = _DiffSpec(diff._mode, ("X",), ("enzyme_dup",), ("X",), "test-version", None, False, opt=diff._opt)
    assert spec.pipeline("fwddiffekernel", ("*fp32",), spec.arg_activities) == (
        "enzyme-triton-opt{detach-softmax-shift=true expand-padded-dots=true detach-attention-shift=true},"
        "enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,"
        "enzyme-triton-opt{simplify-rms-jvp=true}")
    assert "simplify-rms-jvp" not in vtc._autodiff._enzyme_pipeline("ForwardMode")
    assert "simplify-rms-jvp" not in vtc._autodiff._enzyme_pipeline("ReverseModeCombined", fast_math=True)
    with pytest.raises(ValueError, match="pass_pipeline replaces"):
        autodiff(kernel, pass_pipeline="enzyme-wrap{...}", fast_math=True)
    with pytest.raises(TypeError, match="fast_math must be a boolean"):
        autodiff(kernel, fast_math="false")


def test_zeroed_grad_args_validation():
    @triton.jit
    def kernel(x):
        pass

    with pytest.raises(ValueError, match="requires reverse mode"):
        autodiff(kernel, mode="ForwardMode", zeroed_grad_args="x")
    with pytest.raises(ValueError, match="Unknown Triton kernel argument"):
        autodiff(kernel, zeroed_grad_args="dx")
    with pytest.raises(ValueError, match="pass_pipeline replaces"):
        autodiff(kernel, pass_pipeline="enzyme-wrap{...}", zeroed_grad_args="x")
    reverse = autodiff(zeroed_grad_args=("x", "x"))(kernel)
    assert reverse._opt.zeroed_grad_args == ("x",)
    for arg in (Const(object()), DuplicatedNoNeed(object(), object())):
        with pytest.raises(TypeError, match="zeroed_grad_args requires a Duplicated input"):
            reverse._flatten_args((), {"x": arg})


def test_concurrent_pipelines_isolate_alias_specializations(monkeypatch):
    monkeypatch.setattr(triton.knobs.runtime, "add_stages_inspection_hook", None)
    taped = _DiffSpec("ReverseModeCombined", ("x",), ("enzyme_dup",), ("x",), "test", None, False)
    replay = replace(taped, opt=_TritonOpt(noalias_args=(0,)))
    started, entered = Event(), Event()

    def compile_replay():
        started.set()
        with _autodiff_pipeline(replay):
            entered.set()
            return triton.knobs.runtime.add_stages_inspection_hook()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with _autodiff_pipeline(taped):
            pending = pool.submit(compile_replay)
            assert started.wait(5)
            assert not entered.wait(0.1)
            assert triton.knobs.runtime.add_stages_inspection_hook() == _pipeline_cache_key(taped)
        assert pending.result(timeout=5) == _pipeline_cache_key(replay)
    assert triton.knobs.runtime.add_stages_inspection_hook is None


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_auto_replay_checks_all_pointer_arguments():
    names = ("x", "BLOCK", "scale", "weight", "out")
    specialization = [("*fp32", "D"), ("constexpr", 64), ("fp32", None), ("*fp32", "D"), ("*fp32", "D")]
    device = torch.cuda.current_device()
    x, dx, weight, out, seed = (torch.empty(64, device="cuda") for _ in range(5))
    args = dict(x=(x, dx), BLOCK=(64,), scale=(1.5,), weight=(weight,), out=(out, seed))

    def candidates(**overrides):
        return _noalias_args(names, specialization, args | overrides, device)

    assert candidates() == (0, 3, 4)
    # Even non-overlapping views share the allocation a raw pointer can address.
    assert candidates(x=(x[:32], dx), weight=(x[32:],)) == (4,)
    assert candidates(weight=(x[16:],)) == (4,)
    assert candidates(weight=(dx[16:],)) == (0, 4)
    assert candidates(out=(out, x)) == (3, 4)
    assert candidates(out=(out, weight.data_ptr())) == ()
    assert candidates(weight=(torch.empty(64),)) == ()
    assert candidates(weight=(weight[:0],)) == ()
    assert _noalias_args(names, specialization, args, device, ("out",)) == (0, 3, 4, 5)
    shared = args | {"weight": (seed[16:],)}
    assert _noalias_args(names, specialization, shared, device, ("out",)) == (0, 4)


@pytest.mark.parametrize("mode", ["ForwardMode", "ReverseModeCombined"])
def test_autodiff_mode_and_arguments(mode):

    @triton.jit
    def kernel(x, scale, output, BLOCK: tl.constexpr):
        pass

    x, dx, output, seed = (object() for _ in range(4))
    diff = autodiff(kernel, mode=mode)
    assert diff.primal is kernel
    assert diff._mode == mode
    args, kwargs, bound, flat, seeds, activities = diff._flatten_args(
        (Duplicated(x, dx), ), {"scale": Const(2.0), "output": Duplicated(output, seed), "BLOCK": 128, "num_warps": 4})
    assert args == (x, 2.0, output, 128)
    assert kwargs == {"num_warps": 4}
    assert bound == {"x": x, "scale": 2.0, "output": output, "BLOCK": 128}
    assert flat == {"x": (x, dx), "scale": (2.0, ), "output": (output, seed), "BLOCK": (128, )}
    assert seeds == ()
    assert activities == ("enzyme_dup", "enzyme_const", "enzyme_dup", "enzyme_const")


def test_duplicated_no_need_is_reverse_only():
    @triton.jit
    def kernel(out):
        pass

    output, seed = object(), object()
    arg = DuplicatedNoNeed(output, seed)
    _, _, _, flat, _, activities = autodiff(kernel)._flatten_args((), {"out": arg})
    assert flat == {"out": (output, seed)}
    assert activities == ("enzyme_dupnoneed",)
    for activity in ("dupnoneed", "duplicatednoneed", "enzyme_dupnoneed"):
        diff = autodiff(kernel, arg_activities=(activity,))
        assert diff._flatten_args((Duplicated(output, seed),), {})[-1] == activities
        with pytest.raises(TypeError, match="must be wrapped"):
            diff._flatten_args((output,), {})
    with pytest.raises(TypeError, match="requires reverse mode"):
        fwddiff(kernel)._flatten_args((arg,), {})
    with pytest.raises(TypeError, match="requires reverse mode"):
        fwddiff(kernel, arg_activities=("dupnoneed",))


def test_named_saved_output_contract():
    @triton.jit
    def kernel(y, lse):
        pass

    y, seed, lse = torch.empty(3), torch.empty(3), torch.empty(3)
    diff = autodiff(kernel, saved_output_args=("lse", "y", "y"))
    _, _, _, flat, seeds, activities = diff._flatten_args((Duplicated(y, seed),), {"lse": Const(lse)})
    assert diff._opt.saved_outputs == ("y", "lse")
    assert seeds == ("y",)
    assert activities == ("enzyme_dup", "enzyme_const")
    assert flat == {"y": (y, seed), "lse": (lse,)}
    with pytest.raises(ValueError, match="Unknown"):
        autodiff(kernel, saved_output_args="missing")
    with pytest.raises(ValueError, match="requires reverse mode"):
        autodiff(kernel, saved_output_args="y", mode="ForwardMode")
    with pytest.raises(ValueError, match="must be disjoint"):
        autodiff(kernel, saved_output_args="y", zeroed_grad_args="y")
    with pytest.raises(TypeError, match="Conflicting activity"):
        diff._flatten_args((DuplicatedNoNeed(y, seed), Const(lse)), {})
    with pytest.raises(TypeError, match="requires a tensor"):
        diff._flatten_args((Duplicated(y, seed), Const(None)), {})
    with pytest.raises(ValueError, match="replaces the default pipeline"):
        autodiff(kernel, saved_output_args="y", pass_pipeline="enzyme-wrap{...}")
    with pytest.raises(TypeError, match="Conflicting activity"):
        configured = autodiff(kernel, saved_output_args="y", arg_activities=("dupnoneed", "const"))
        configured._flatten_args((Duplicated(y, seed), Const(lse)), {})
    for invalid in (seed.double(), seed[:1], torch.empty(6)[::2]):
        with pytest.raises(ValueError, match="matching contiguous"):
            diff._flatten_args((Duplicated(y, invalid), Const(lse)), {})
    with pytest.raises(TypeError, match="real forward outputs"):
        vtc.torch.autograd(lambda x: x, grid=(1,), vjp=(diff, lambda *_: ()))


def test_saved_output_specialization():
    spec = _DiffSpec("ReverseModeCombined", ("x", "stride", "out", "lse"),
                     ("enzyme_dup", "enzyme_const", "enzyme_dup", "enzyme_const"),
                     ("x", "out", "lse"), "test", None, False)
    saved = replace(spec, opt=_TritonOpt(saved_outputs=("out", "lse"), noalias_args=(2, 4)))
    assert saved.output_args() == {2: "out", 4: "lse"}
    assert _pipeline_cache_key(spec) != _pipeline_cache_key(saved)
    pipeline = saved.pipeline("backward", ("*fp32",) * 3, ("enzyme_dup", "enzyme_dup", "enzyme_const"))
    assert "saved-output-args=2,4" in pipeline.split("enzyme-wrap")[1]
    assert "reuse-saved-lse" not in pipeline
    assert "reuse-saved-rsqrt" not in pipeline
    fast = replace(saved, opt=replace(saved.opt, fast_math=True))
    pipeline = fast.pipeline("backward", ("*fp32",) * 3, ("enzyme_dup", "enzyme_dup", "enzyme_const"))
    assert "reuse-saved-lse=true" in pipeline
    assert "reuse-saved-rsqrt=true" in pipeline


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_indexed_int64(fresh_triton_cache):
    @triton.jit
    def selected(x, label, y):
        row = tl.program_id(0)
        i = tl.arange(0, 128)
        idx = tl.load(label + row)
        a = tl.load(x + row * 128 + i).to(tl.float32)
        v = tl.sum(tl.where(i == idx, a, 0.), axis=0)
        # Keep the primal selected element live in the VJP, including
        # on a miss. A truncated 64-bit target would leak into the row.
        tl.store(y + row * 128 + i, v * a)

    x = torch.linspace(-2., 2., 512, device="cuda", dtype=torch.bfloat16).view(4, 128)
    idx = torch.tensor([-1, 3, 127, 2**32 + 3], dtype=torch.int64, device="cuda")
    seed = torch.full_like(x, 0.5)
    dx = torch.zeros_like(x)
    rev = autodiff(selected, fast_math=True, zeroed_grad_args="x")
    k = rev[(4,)](Duplicated(x, dx), Const(idx), DuplicatedNoNeed.from_seed(seed))
    # Only the dot of a with its incoming seed is still reduced.
    assert k.asm["ttir"].count('"tt.reduce"') == 1
    xt = x.double().requires_grad_()
    hit = idx[:, None] == torch.arange(128, device="cuda")
    (xt * (xt * hit).sum(1, keepdim=True)).backward(seed.double())
    torch.testing.assert_close(dx, xt.grad.to(x.dtype))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_descriptor_seed(fresh_triton_cache, monkeypatch):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("TMA requires Hopper or later")

    @triton.jit
    def project(x, y, twice: tl.constexpr):
        data = tl.make_tensor_descriptor(x, [16, 16], [16, 1], [16, 16])
        out = tl.make_tensor_descriptor(y, [16, 16], [16, 1], [16, 16])
        a = data.load([0, 0])
        if twice:
            out.store([0, 0], a)
        out.store([0, 0], a * a)

    x = torch.linspace(-2., 2., 256, device="cuda").view(16, 16)
    seed = torch.linspace(1., 3., 256, device="cuda").view_as(x)
    before = seed.clone()
    copies = []
    clone = torch.Tensor.clone

    def track(t, *args, **kwargs):
        if t is seed:
            copies.append(t)
        return clone(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", track)
    reverse = autodiff(project, fast_math=True)
    for twice in [False, True, True, False]:
        copies.clear()
        dx = torch.zeros_like(x)
        k = reverse[(1,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), twice)
        assert ("tt.descriptor_store" in k.asm["ttir"]) == twice
        assert len(copies) == int(twice)
        assert torch.equal(seed, before)
        torch.testing.assert_close(dx, 2 * x * seed)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_descriptor_replay(fresh_triton_cache):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("TMA requires Hopper or later")

    @triton.jit
    def energy(x, y):
        data = tl.make_tensor_descriptor(x, [64, 16], [16, 1], [16, 16])
        out = tl.make_tensor_descriptor(y, [16, 16], [16, 1], [16, 16])
        total = tl.full((16, 16), 0., tl.float32)
        for k in range(0, 64, 16):
            a = data.load([k, 0])
            total += a * a
        out.store([0, 0], total)

    x = torch.linspace(-2., 1., 1024, device="cuda").view(64, 16)
    seed = torch.linspace(-1., 2., 256, device="cuda").view(16, 16)
    y, dx = torch.empty_like(seed), torch.zeros_like(x)
    rev = autodiff(energy, fast_math=True)
    k = rev[(1,)](Duplicated(x, dx), Duplicated(y, seed.clone()))
    # The four TMA descriptors still use backend workspace. The 4 KiB
    # tape holding all data tiles should disappear independently.
    assert "ttg.global_scratch_alloc" not in k.asm["ttir"]
    assert k.asm["ttir"].count("tt.descriptor_load ") == 3
    torch.testing.assert_close(y, x.view(4, 16, 16).double().square().sum(0).float())
    torch.testing.assert_close(dx, 2 * x * seed.repeat(4, 1))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("mode", ["ForwardMode", "ReverseModeCombined"])
def test_plain_sigmoid(mode, fresh_triton_cache):
    @triton.jit
    def silu(x, y):
        i = tl.arange(0, 256)
        a = tl.load(x + i)
        tl.store(y + i, a * tl.sigmoid(a))

    # The direct chain rule has an inf * 0 intermediate below -89.
    x = torch.linspace(0.125, 1., 256, device="cuda") * 300 - 160
    seed = torch.linspace(-1., 2., 256, device=x.device)
    y, grad = torch.empty_like(x), torch.zeros_like(x)
    dx, dy = (seed, grad) if mode == "ForwardMode" else (grad, seed.clone())
    diff = autodiff(silu, mode=mode, fast_math=True)
    k = diff[(1,)](Duplicated(x, dx), Duplicated(y, dy))
    ref = x.double().requires_grad_()
    expected = ref * ref.sigmoid()
    expected.backward(seed.double())
    torch.testing.assert_close(y, expected.float(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(grad, ref.grad.float(), rtol=2e-5, atol=2e-6)
    assert k.asm["ttir"].count("math.exp ") == 1


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_libdevice_rsqrt(fresh_triton_cache):
    @triton.jit
    def kernel(x, y):
        i = tl.arange(0, 128)
        tl.store(y + i, rsqrt(tl.load(x + i)))

    x = torch.logspace(-5, 3, 128, device="cuda")
    seed = torch.linspace(-2., 2., x.numel(), device="cuda")
    y, dy, dx = [torch.empty_like(x) for _ in range(3)]
    expected = -0.5 * seed.double() * x.double().rsqrt().pow(3)
    fwd = fwddiff(kernel)[(1,)](Duplicated(x, seed), Duplicated(y, dy))
    assert "__nv_rsqrtf" in fwd.asm["ttir"]
    torch.testing.assert_close(y, x.double().rsqrt().float())
    torch.testing.assert_close(dy, expected.float(), atol=1e-7, rtol=2e-5)
    before = y.clone()
    reverse = autodiff(kernel, zeroed_grad_args="x", saved_output_args="y")
    rev = reverse[(1,)](Duplicated(x, dx.zero_()), Duplicated(y, seed))
    assert "__nv_rsqrtf" not in rev.asm["ttir"]
    assert torch.equal(y, before)
    torch.testing.assert_close(dx, expected.float(), atol=1e-7, rtol=2e-5)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_interleaved_pairs(fresh_triton_cache):
    @triton.jit
    def rotate(x, out):
        offsets = tl.arange(0, 64)[:, None] * 2 + tl.arange(0, 2)[None, :]
        a, b = tl.split(tl.load(x + offsets))
        tl.store(out + offsets, tl.join(a - 2 * b, 2 * a + b))

    gen = torch.Generator(device="cuda").manual_seed(7)
    x, seed = [torch.randn(64, 2, generator=gen, device="cuda") for _ in range(2)]
    orig = x.double().requires_grad_()
    a, b = orig.unbind(dim=-1)
    expected = torch.stack((a - 2 * b, 2 * a + b), dim=-1)
    expected.backward(seed.double())
    dx = torch.zeros_like(x)
    reverse = autodiff(rotate, fast_math=True, zeroed_grad_args="x")
    reverse[(1,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed))
    torch.testing.assert_close(dx, orig.grad.float())


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("fast_math", [False, True])
def test_reverse_saved_normalization(fast_math, fresh_triton_cache):
    @triton.jit
    def normalize(x, y, mean, rstd, width):
        rows = tl.program_id(0) * 4 + tl.arange(0, 4)
        offsets = rows[:, None] * 64 + tl.arange(0, 64)[None, :]
        p, q = mean + rows, rstd + rows
        a = tl.load(x + offsets)
        m = tl.sum(a, axis=1) / width
        c = a - m[:, None]
        r = tl.rsqrt(tl.sum(c * c, axis=1) / width + 1.0e-5)
        tl.store(p, m)
        tl.store(q, r)
        tl.store(y + offsets, c * r[:, None])

    gen = torch.Generator(device="cuda").manual_seed(42)
    x, seed = [torch.randn(8, 64, device="cuda", generator=gen) for _ in range(2)]
    x[0].zero_()
    x[1].mul_(0.001)
    orig = x.double().requires_grad_()
    centered = orig - orig.mean(dim=1, keepdim=True)
    expected = centered * (centered.square().mean(dim=1, keepdim=True) + 1.0e-5).rsqrt()
    expected.backward(seed.double())
    y, dx = torch.empty_like(x), torch.zeros_like(x)
    m, r = [torch.empty(8, device="cuda") for _ in range(2)]
    normalize[(2,)](x, y, m, r, 64)
    before = (m.clone(), r.clone())
    rev = autodiff(normalize, fast_math=fast_math, zeroed_grad_args="x", saved_output_args=("mean", "rstd"))
    k = rev[(2,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), Const(m), Const(r), 64)
    ttir = k.asm["ttir"]
    assert "math.rsqrt " not in ttir
    # Row dot product and centering are live. Strict math also needs the
    # original variance as a denominator.
    assert ttir.count('"tt.reduce"') == (2 if fast_math else 3)
    assert torch.equal(m, before[0]) and torch.equal(r, before[1])
    torch.testing.assert_close(dx, orig.grad.float(), atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("axis", [0, 1])
def test_reverse_gather_window(axis, fresh_triton_cache):
    @triton.jit
    def window(x, y, start, AXIS: tl.constexpr):
        rows = tl.arange(0, 16)
        cols = tl.arange(0, 8)
        v = tl.load(x + rows[:, None] * 16 + rows[None, :])
        r = start + cols
        if AXIS == 1:
            idx = r[None, :] + tl.zeros((16, 8), tl.int32)
            pos = rows[:, None] * 8 + cols[None, :]
        else:
            idx = r[:, None] + tl.zeros((8, 16), tl.int32)
            pos = cols[:, None] * 16 + rows[None, :]
        tl.store(y + pos, tl.gather(v, idx, axis=AXIS))

    torch.manual_seed(5)
    x = torch.randn((16, 16), device="cuda")
    dy = torch.randn((16, 8) if axis else (8, 16), device="cuda")
    y = torch.empty_like(dy)
    dx = torch.randn_like(x)
    expected = dx.clone()
    reverse = autodiff(window)
    for start in (0, 3, 8):
        idx = torch.arange(start, start + 8, device="cuda")
        expected.index_add_(axis, idx, dy)
        k = reverse[(1,)](Duplicated(x, dx), Duplicated(y, dy.clone()), start, axis)
        torch.testing.assert_close(y, x.index_select(axis, idx), rtol=0, atol=0)
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)
        assert "scf.for" not in k.asm["ttir"]


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_nested_input_replay(fresh_triton_cache):
    @triton.jit
    def fold(x, w, y, stride):
        i = tl.arange(0, 32)
        acc = tl.full((32,), 0.0, tl.float32)
        for batch in range(3):
            for j in range(0, 96, 32):
                pos = batch * stride + j + i
                a = tl.load(x + pos)
                b = tl.load(w + pos)
                acc += a * b
        tl.store(y + i, acc)

    torch.manual_seed(44)
    x = torch.randn((3, 4, 32), device="cuda")
    w = torch.randn_like(x)
    seed = torch.randn(32, device="cuda")
    dx, dw = torch.zeros_like(x), torch.zeros_like(w)
    xv, wv = (v.double().requires_grad_() for v in (x, w))
    out = (xv[:, :3] * wv[:, :3]).sum((0, 1))
    grads = torch.autograd.grad(out, (xv, wv), seed.double())
    grad = autodiff(fold, zeroed_grad_args=("x", "w"))
    kernel = grad[(1,)](
        Duplicated(x, dx), Duplicated(w, dw), DuplicatedNoNeed.from_seed(seed),
        x.stride(0),
    )
    for value, reference in zip((dx, dw), grads, strict=True):
        torch.testing.assert_close(value, reference.float(), atol=1e-6, rtol=1e-6)
    assert kernel.metadata.global_scratch_size == 0


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("width", [3, 4])
def test_reverse_flattened_offsets(width, fresh_triton_cache):
    @triton.jit
    def weighted(x, weight, y, n, pitch, width):
        i = tl.arange(0, 32)
        acc = tl.full((32,), 0.0, tl.float32)
        for j in range(12):
            col = i + (j % width)
            a = tl.load(x + (j // width) * pitch + col, col < n, 0.0)
            w = tl.load(weight + j * 32 + i) + 1.0
            acc += a * w
        tl.store(y + i, acc)

    torch.manual_seed(7)
    n = 31
    x = torch.randn((12 // width, 43), device="cuda")
    w = torch.randn((12, 32), device="cuda")
    seed = torch.randn(32, device="cuda")
    before = (x.clone(), w.clone(), seed.clone())
    xv = x.double().requires_grad_()
    wv = w.double().requires_grad_()
    col = torch.arange(32, device="cuda")[None, :] + torch.arange(12, device="cuda")[:, None] % width
    row = torch.arange(12, device="cuda")[:, None] // width
    y = (torch.where(col < n, xv[row, col], 0.) * (wv + 1)).sum(0)
    expected = torch.autograd.grad(y, (xv, wv), seed.double())
    dx, dw = torch.zeros_like(x), torch.zeros_like(w)
    grad = autodiff(weighted, fast_math=True, zeroed_grad_args=("x", "weight"))
    kernel = grad[(1,)](
        Duplicated(x, dx), Duplicated(w, dw), DuplicatedNoNeed.from_seed(seed),
        n, x.stride(0), width,
    )
    for value, reference in zip((dx, dw), expected, strict=True):
        torch.testing.assert_close(value, reference.float(), atol=2e-6, rtol=2e-6)
    for value, original in zip((x, w, seed), before, strict=True):
        assert torch.equal(value, original)
    assert kernel.metadata.global_scratch_size == 0


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype, span, fast, fresh", [
    (torch.float32, 256, True, True),
    (torch.float32, 256, True, False),
    (torch.float64, 384, True, True),
    (torch.float32, 246, True, True),
    (torch.float32, 32, True, False),
    (torch.float32, 48, True, True),
    (torch.float64, 64, True, True),
    (torch.float32, 32, False, True),
    (torch.float32, 256, False, True),
])
def test_reverse_uniform_gradient_address(dtype, span, fast, fresh, fresh_triton_cache):
    @triton.jit
    def gather(x, y, valid, n, stride, SPAN: tl.constexpr, WIDE: tl.constexpr):
        lane = tl.arange(0, 128)
        i = tl.program_id(0) * 128 + lane
        if WIDE:
            i = tl.program_id(0).to(tl.int64) * 128 + lane.to(tl.int64)
        group = (i // 2) // (SPAN // 2) % 7
        use = tl.load(valid + i, mask=i < n, other=0) > 0
        v = tl.load(x + group * stride + 1, mask=use, other=0)
        tl.store(y + i, v, mask=i < n)

    n = 19 * 128 - 17
    torch.manual_seed(13)
    x = torch.randn((7, 5), device="cuda", dtype=dtype)
    i = torch.arange(n, device=x.device)
    idx = i // span % 7
    # Lane zero can be inactive, and all programs for group two are inactive.
    valid = ((i % 7 != 0) & (idx != 2)).int()
    seed = torch.randn(n, device=x.device, dtype=x.dtype)
    dx = torch.zeros_like(x) if fresh else torch.randn_like(x)
    if not fresh:
        dx[2, 1] = -0.0
    x_ref = x.double().requires_grad_()
    y_ref = torch.where(valid.bool(), x_ref[idx, 1], 0.)
    (grad,) = torch.autograd.grad(y_ref, x_ref, seed.double())
    expected = dx.double() + grad
    before = x.clone(), seed.clone(), valid.clone()
    reverse = autodiff(gather, fast_math=fast, zeroed_grad_args=("x",) if fresh else ())

    def run(g):
        return reverse[(triton.cdiv(n, 128) + 1,)](
            Duplicated(x, dx), DuplicatedNoNeed.from_seed(g), Const(valid),
            n, x.stride(0), span, dtype == torch.float64,
        )

    kernel = run(seed)
    updates = [line for line in kernel.asm["ttir"].splitlines() if "tt.atomic_rmw fadd" in line]
    assert len(updates) == 1
    width = min(span & -span, 128) if fast else 1
    if width < 16:
        width = 1
    assert ("tensor<" not in updates[0]) == (width == 128)
    if width != 128:
        assert f"tensor<{128 // width}x!tt.ptr" in updates[0]
    for actual, original in zip((x, seed, valid), before, strict=True):
        assert torch.equal(actual, original)
    if not fresh:
        assert torch.signbit(dx[2, 1])
    if dtype == torch.float64:
        torch.testing.assert_close(dx, expected, rtol=1e-11, atol=1e-12)
    else:
        torch.testing.assert_close(dx, expected.float(), rtol=3e-6, atol=5e-5)
        # A local sum of subnormal inputs must still respect CUDA atomic FTZ.
        dx.zero_()
        run(torch.full_like(seed, 2.0**-127))
        assert not dx.count_nonzero()


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype, span, fast, fresh, updates", [
    (torch.float32, 197, True, True, 3),
    (torch.float64, 197, True, True, 3),
    (torch.float64, 197, True, False, 1),
    (torch.float32, 391, True, False, 2),
    (torch.float32, 61, True, True, 1),
    (torch.float32, 197, False, True, 1),
])
def test_reverse_straddling_rows(dtype, span, fast, fresh, updates, fresh_triton_cache):
    @triton.jit
    def gather(x, y, valid, n, SPAN: tl.constexpr):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        row = (i // SPAN) % 5
        active = tl.load(valid + i, mask=i < n, other=0) > 0
        v = tl.load(x + row, mask=active, other=0)
        tl.store(y + i, v, mask=i < n)

    n = 16 * 256 - 11
    torch.manual_seed(53)
    x = torch.randn(5, device="cuda", dtype=dtype)
    i = torch.arange(n, device=x.device)
    row = i // span % 5
    # The three representative lanes can all be masked out. Row two
    # never receives an update, even when it lies between active rows.
    valid = ((i % 128 != 0) & (i % 256 != 255) & (row != 2) & (i // 256 != 4)).int()
    seed = torch.randn(n, device=x.device, dtype=dtype)
    dx = torch.zeros_like(x) if fresh else torch.randn_like(x)
    if not fresh:
        dx[2] = -0.0
    x_ref = x.double().requires_grad_()
    y_ref = torch.where(valid.bool(), x_ref[row], 0.)
    (grad,) = torch.autograd.grad(y_ref, x_ref, seed.double())
    expected = dx.double() + grad
    before = x.clone(), seed.clone(), valid.clone()
    reverse = autodiff(gather, fast_math=fast, zeroed_grad_args=("x",) if fresh else ())

    def run(g):
        return reverse[(triton.cdiv(n, 256) + 1,)](
            Duplicated(x, dx), DuplicatedNoNeed.from_seed(g), Const(valid), n, span,
        )

    kernel = run(seed)
    atomics = [line for line in kernel.asm["ttir"].splitlines() if "tt.atomic_rmw fadd" in line]
    assert len(atomics) == updates
    assert all(("tensor<" in line) == (updates == 1) for line in atomics)
    for actual, original in zip((x, seed, valid), before, strict=True):
        assert torch.equal(actual, original)
    if not fresh:
        assert torch.signbit(dx[2])
    if dtype == torch.float64:
        torch.testing.assert_close(dx, expected, rtol=1e-11, atol=1e-12)
    else:
        torch.testing.assert_close(dx, expected.float(), rtol=3e-6, atol=5e-5)
        dx.zero_()
        run(torch.full_like(seed, 2.0**-127))
        assert not dx.count_nonzero()


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("rows,fast", [(17, True), (64, True), (17, False), (65, True)])
def test_reverse_short_wide_column_sums(rows, fast, fresh_triton_cache):
    @triton.jit
    def moments(x, mean, m2, cols, ROWS: tl.constexpr):
        c = tl.program_id(0) * 8 + tl.arange(0, 8)
        mask = c < cols
        total = tl.full((8,), 0, tl.float64)
        for i in range(ROWS):
            val = tl.load(x + c + i * cols, mask=mask, other=0.).to(tl.float64)
            total += tl.where(mask, val, 0.)
        center = total / ROWS
        acc = tl.full((8,), 0, tl.float64)
        for j in range(ROWS):
            val = tl.load(x + c + j * cols, mask=mask, other=0.).to(tl.float64)
            delta = val - center
            acc += tl.where(mask, delta * delta, 0.)
        tl.store(mean + c, center, mask=mask)
        tl.store(m2 + c, acc, mask=mask)

    x = torch.randn(rows, 11, device="cuda")
    x[:, 0] = 2.5
    x[:, 1] += 1.0e5
    point = x.cpu().double().requires_grad_()
    mu = point.mean(0)
    sumsq = (point - mu).square().sum(0)
    y, z = (v.detach().float().cuda() for v in (mu, sumsq))
    dy, dz = torch.randn_like(y), torch.randn_like(z)
    snapshot = [t.clone() for t in (x, y, z, dy, dz)]
    dx = torch.zeros_like(x)
    rev = autodiff(moments, fast_math=fast, strong_zero=True,
                   saved_output_args=("mean", "m2"), zeroed_grad_args=("x",))
    kernel = rev[(2,)](
        Duplicated(x, dx), Duplicated(y, dy), Duplicated(z, dz), 11, ROWS=rows, num_warps=1,
    )
    (ref,) = torch.autograd.grad((mu, sumsq), point, (dy.cpu().double(), dz.cpu().double()))
    torch.testing.assert_close(dx.cpu().double(), ref, rtol=1e-6, atol=1e-6)
    for actual, old in zip((x, y, z, dy, dz), snapshot, strict=True):
        assert torch.equal(actual, old)
    assert ("scf.for" not in kernel.asm["ttir"]) == (fast and rows <= 64)


@pytest.mark.parametrize("wide", [True, False])
def test_reverse_reconstructs_integer_offsets(wide, fresh_triton_cache):
    @triton.jit
    def planes(src, dst, n, pitch, WIDE: tl.constexpr):
        idx = tl.arange(0, 32)
        if WIDE:
            idx = idx.to(tl.int64)
            pitch = pitch.to(tl.int64)
        for _ in range(tl.minimum(n, 4)):
            tl.store(dst + idx, tl.load(src + idx))
            idx += pitch

    reverse = autodiff(planes, zeroed_grad_args=("src",))
    for count in (2, 4):
        x = torch.randn(4, 37, device="cuda")
        seed = torch.randn_like(x)
        original = seed.clone()
        dx = torch.zeros_like(x)
        kernel = reverse[(1,)](
            Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed),
            count, 37, WIDE=wide, num_warps=1,
        )
        expected = torch.zeros_like(x)
        expected[:count, :32] = seed[:count, :32]
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)
        assert torch.equal(seed, original)
        assert kernel.metadata.global_scratch_size == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton autodiff")
def test_reverse_replays_dynamic_nested_inputs(fresh_triton_cache):
    @triton.jit
    def nested(x, w, y, outer, inner):
        i = tl.arange(0, 32)
        acc = tl.full((32,), 0., tl.float32)
        for b in range(tl.minimum(outer, 4)):
            for j in range(0, tl.minimum(inner, 128), 32):
                pos = b * inner + j + i
                a = tl.load(x + pos, j + i < inner, 0.)
                c = tl.load(w + pos, j + i < inner, 0.)
                acc += a * c
        tl.store(y + i, acc)

    reverse = autodiff(nested, zeroed_grad_args=("x", "w"))
    for rows, cols in ((2, 89), (3, 41)):
        x = torch.randn(rows, cols, device="cuda")
        w = torch.randn_like(x)
        seed = torch.randn(32, device="cuda")
        dx, dw = torch.zeros_like(x), torch.zeros_like(w)
        kernel = reverse[(1,)](
            Duplicated(x, dx), Duplicated(w, dw),
            DuplicatedNoNeed.from_seed(seed), rows, cols, num_warps=1,
        )
        xv, wv = (t.double().requires_grad_() for t in (x, w))
        values = torch.nn.functional.pad(xv * wv, (0, -cols % 32))
        ref = values.reshape(-1, 32).sum(0)
        grads = torch.autograd.grad(ref, (xv, wv), seed.double())
        for value, expected in zip((dx, dw), grads, strict=True):
            torch.testing.assert_close(value, expected.float(), rtol=1e-6, atol=1e-6)
        assert kernel.metadata.global_scratch_size == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton autodiff")
def test_reverse_replays_immutable_gathers_and_masks(fresh_triton_cache):
    @triton.jit
    def gather(x, idx, w, enabled, y, outer, inner):
        i = tl.arange(0, 32)
        acc = tl.full((32,), 0., tl.float32)
        for b in range(tl.minimum(outer, 4)):
            use = tl.load(enabled + b * 32 + i) == 0.
            tile = tl.full((32,), 0., tl.float32)
            for j in range(0, tl.minimum(inner, 128), 32):
                pos = b * inner + j + i
                mask = j + i < inner
                a = tl.load(x + pos, mask, 0.)
                ix = tl.load(idx + pos, mask, 0)
                c = tl.load(w + ix, mask, 0.)
                tile += a * (1. - c)
            acc += tl.where(use, tile, 0.)
        tl.store(y + i, acc)

    reverse = autodiff(gather, zeroed_grad_args=("x",))
    for rows, cols in ((2, 89), (3, 41)):
        x = torch.randn(rows, cols, device="cuda")
        w = torch.randn(97, device="cuda")
        idx = torch.randint(w.numel(), x.shape, dtype=torch.int32, device="cuda")
        enabled = torch.randint(2, (rows, 32), device="cuda").float()
        seed = torch.randn(32, device="cuda")
        dx = torch.zeros_like(x)
        kernel = reverse[(1,)](
            Duplicated(x, dx), Const(idx), Const(w), Const(enabled),
            DuplicatedNoNeed.from_seed(seed), rows, cols, num_warps=1,
        )
        xv = x.double().requires_grad_()
        values = torch.nn.functional.pad(xv * (1. - w.double()[idx]), (0, -cols % 32))
        tiles = values.reshape(rows, -1, 32).sum(1)
        ref = torch.where(enabled == 0., tiles, 0.).sum(0)
        (expected,) = torch.autograd.grad(ref, (xv,), seed.double())
        torch.testing.assert_close(dx, expected.float(), rtol=1e-6, atol=1e-6)
        assert kernel.metadata.global_scratch_size == 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_reverse_small_loop_scatter_cost(dtype, fresh_triton_cache):
    @triton.jit
    def taps(x, y, rows, n, WIDE: tl.constexpr):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        start = (i // 256) * 32
        acc = tl.full((128,), 0., tl.float64 if WIDE else tl.float32)
        for j in range(0, rows):
            left = tl.load(x + start + j, mask=i < n, other=0.)
            right = tl.load(x + start + 16 + j, mask=(i < n) & (i % 3 != 0), other=0.)
            acc += left + right
        tl.store(y + i, acc, mask=i < n)

    torch.manual_seed(41)
    n = 5 * 128 - 7
    x = torch.randn(3, 32, dtype=dtype, device="cuda")
    seed = torch.randn(n, dtype=dtype, device="cuda")
    rev = autodiff(taps, fast_math=True, zeroed_grad_args=("x",))
    for rows in (6, 11):
        dx = torch.zeros_like(x)
        kernel = rev[(5,)](
            Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), rows, n,
            dtype == torch.float64, num_warps=4,
        )
        point = x.cpu().double().requires_grad_()
        i = torch.arange(n)
        a = point[i // 256, :rows]
        b = point[i // 256, 16:16 + rows]
        out = (a + torch.where((i % 3 != 0)[:, None], b, 0.)).sum(1)
        (grad,) = torch.autograd.grad(out, point, seed.cpu().double())
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        torch.testing.assert_close(dx.cpu().double(), grad, rtol=tol, atol=tol)
        adds = [line for line in kernel.asm["ttir"].splitlines() if "tt.atomic_rmw fadd" in line]
        assert len(adds) == 2
        assert all(("tensor<" in line) == (dtype == torch.float64) for line in adds)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton autodiff")
def test_reverse_replays_per_lane_centered_rows(fresh_triton_cache):
    @triton.jit
    def centered(x, center, out, rows: tl.constexpr):
        lane = tl.arange(0, 32)
        shift = tl.load(center + lane)
        total = tl.full((32,), 0., tl.float32)
        for i in range(rows):
            v = tl.load(x + i * 32 + lane)
            total += tl.exp(v - shift)
        tl.store(out + lane, total)

    x = torch.randn(137, 32, device="cuda")
    center = x.amax(dim=0)
    seed = torch.randn_like(center)
    dx = torch.zeros_like(x)
    kernel = autodiff(centered, fast_math=True, zeroed_grad_args=("x",))[(1,)](
        Duplicated(x, dx), Const(center), DuplicatedNoNeed.from_seed(seed),
        x.shape[0], num_warps=1,
    )
    xv = x.double().requires_grad_()
    y = torch.exp(xv - center.double()).sum(0)
    (expected,) = torch.autograd.grad(y, (xv,), seed.double())
    torch.testing.assert_close(dx, expected.float(), rtol=2e-6, atol=1e-7)
    assert kernel.metadata.global_scratch_size == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton autodiff")
def test_reverse_fp64_constant_divisor(fresh_triton_cache):
    @triton.jit
    def divide(x, out):
        lane = tl.arange(0, 32)
        value = tl.load(x + lane)
        tl.store(out + lane, value / -3.)

    x = torch.randn(32, dtype=torch.float64, device="cuda")
    seed = torch.randn_like(x)
    seed[:4] = torch.tensor([1., 0., 1e-300, 1e300], device="cuda", dtype=x.dtype)
    old = seed.clone()
    for fast in (False, True):
        dx = torch.zeros_like(x)
        reverse = autodiff(divide, fast_math=fast, zeroed_grad_args=("x",))
        kernel = reverse[(1,)](
            Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), num_warps=1,
        )
        torch.testing.assert_close(dx.cpu(), old.cpu() / -3., rtol=3e-16 if fast else 0., atol=0.)
        assert torch.equal(seed, old)
        assert ("arith.divf" in kernel.asm["ttir"]) == (not fast)


@pytest.mark.parametrize("fast", [True, False])
def test_reverse_reused_fp64_divisor(fast, fresh_triton_cache):
    @triton.jit
    def quotients(a, b, d, u, v):
        i = tl.arange(0, 32)
        denominator = tl.load(d + i)
        tl.store(u + i, tl.load(a + i) / denominator)
        tl.store(v + i, tl.load(b + i) / denominator)

    # Direct reciprocals of the smallest FP64 inputs overflow, even
    # though both requested quotients are ordinary finite numbers.
    d = torch.tensor(
        [2.0**-1074, -(2.0**-1070), 2.0**-1022, 0.25, -1.5, 3.0, 7.1, 2.0**1023],
        dtype=torch.float64, device="cuda",
    ).repeat(4)
    a, b = d.clone(), d.neg()
    du, dv = d.clone(), d.neg()
    du[4::8] = 0.125
    dv[6::8] = 0.625
    before = d.clone(), du.clone(), dv.clone()
    da, db = torch.zeros_like(a), torch.zeros_like(b)
    reverse = autodiff(quotients, fast_math=fast, zeroed_grad_args=("a", "b"))
    kernel = reverse[(1,)](
        Duplicated(a, da), Duplicated(b, db), Const(d),
        DuplicatedNoNeed.from_seed(du), DuplicatedNoNeed.from_seed(dv), num_warps=1,
    )
    for grad, seed in ((da, du), (db, dv)):
        expected = seed.cpu() / d.cpu()
        torch.testing.assert_close(grad.cpu(), expected, rtol=2e-15, atol=0)
    for actual, original in zip((d, du, dv), before, strict=True):
        assert torch.equal(actual, original)
    assert kernel.asm["ttir"].count("arith.divf") == (1 if fast else 2)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("steps,fast,stages", [(7, True, 3), (7, False, 3), (7, True, 1), (17, True, 3)])
def test_reverse_vector_history(dtype, steps, fast, stages, fresh_triton_cache):
    @triton.jit
    def recurrence(x, y, n, STEPS: tl.constexpr):
        i = tl.program_id(0) * 32 + tl.arange(0, 32)
        a = tl.load(x + i, i < n, other=0.)
        total = a
        for j in range(STEPS):
            a = tl.where(a < 0.3, a + 0.25, a * -0.5)
            total += a * a
        tl.store(y + i, total, i < n)

    n = 71
    x = torch.linspace(-1.25, 1.25, n, dtype=dtype, device="cuda")
    seed = torch.sin(torch.arange(n, device=x.device, dtype=dtype))
    point = x.double().requires_grad_()
    a = total = point
    for _ in range(steps):
        a = torch.where(a < 0.3, a + 0.25, a * -0.5)
        total = total + a * a
    (expected,) = torch.autograd.grad(total, point, seed.double())
    before = x.clone(), seed.clone()
    dx, y = torch.zeros_like(x), torch.empty_like(x)
    reverse = autodiff(recurrence, fast_math=fast, zeroed_grad_args=("x",))
    compiled = reverse[(triton.cdiv(n, 32),)](
        Duplicated(x, dx), Duplicated(y, seed.clone()), n, steps, num_warps=1, num_stages=stages,
    )
    torch.testing.assert_close(y, total.to(y))
    torch.testing.assert_close(dx, expected.to(dx))
    assert torch.equal(x, before[0]) and torch.equal(seed, before[1])
    assert (compiled.metadata.global_scratch_size == 0) == (fast and stages > 1 and steps == 7)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_zero_stride_specialization(fresh_triton_cache):
    @triton.jit
    def bias(x, y, stride, beta):
        lane = tl.arange(0, 256)
        i = tl.program_id(0) * 256 + lane
        v = tl.load(x + lane.to(tl.int64) * stride)
        tl.store(y + i, v * beta)

    # Both strides have the same Triton divisibility. A broadcast proof
    # from the first launch must never be valid for the second.
    x = torch.randn(4096, device="cuda")
    seed = torch.randn(32, 256, generator=torch.Generator().manual_seed(43)).cuda()
    before = x.clone(), seed.clone()
    reverse = autodiff(bias, fast_math=True, zeroed_grad_args=("x",))
    for stride in (0, 16, 0):
        x_ref = x.double().requires_grad_()
        idx = torch.arange(256, device=x.device) * stride
        y = x_ref[idx].expand(32, 256) * -0.75
        (expected,) = torch.autograd.grad(y, x_ref, seed.double())
        dx = torch.zeros_like(x)
        kernel = reverse[(32,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), stride, -0.75)
        assert ('"tt.reduce"' in kernel.asm["ttir"]) == (stride == 0)
        torch.testing.assert_close(dx, expected.float(), rtol=3e-6, atol=1e-5)
        assert torch.equal(x, before[0]) and torch.equal(seed, before[1])


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("fast", [False, True])
def test_reverse_overwrite_unique_shadow(dtype, fast, fresh_triton_cache):
    @triton.jit
    def square(x, n):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        value = tl.load(x + i, mask=i < n, other=0)
        tl.store(x + i, value * value, mask=i < n)

    torch.manual_seed(24)
    n = 391
    x = torch.randn(n, device="cuda", dtype=dtype)
    grad = torch.randn_like(x)
    reverse = autodiff(square, fast_math=fast)
    for _ in range(2):
        ref = x.detach().double().requires_grad_()
        result = ref.square()
        (want,) = torch.autograd.grad(result, ref, grad.double())
        kernel = reverse[(4,)](Duplicated(x, grad), n)
        assert "tt.atomic_rmw" not in kernel.asm["ttir"]
        assert kernel.asm["ttir"].count("tt.store ") == 2
        torch.testing.assert_close(grad, want.to(dtype))
        torch.testing.assert_close(x, result.detach().to(dtype))
    if dtype == torch.float32:
        x.fill_(0.25)
        grad.fill_(2.0**-126)
        reverse[(4,)](Duplicated(x, grad), n)
        assert not grad.count_nonzero()


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reverse_widen_broadcast_sum(dtype, fresh_triton_cache):
    @triton.jit
    def broadcast(w, y):
        col = tl.arange(0, 64)
        rows = tl.program_id(0) * 8 + tl.arange(0, 8)
        a = tl.load(w + col).to(y.dtype.element_ty)
        tl.store(y + rows[:, None] * 64 + col[None, :], a[None, :])

    # Small contributions must reach the FP32 accumulator even if they
    # fall below the spacing at one in the primal's narrower format.
    w = torch.ones(64, device="cuda")
    seed = torch.full((16, 64), 2.0**-12, dtype=dtype, device="cuda")
    seed[::8] = 1
    dw = torch.zeros_like(w)
    reverse = autodiff(broadcast, fast_math=True)
    k = reverse[(2,)](Duplicated(w, dw), DuplicatedNoNeed.from_seed(seed))
    assert "tt.atomic_rmw fadd" in k.asm["ttir"]
    assert "arith.addf" in k.asm["ttir"]
    torch.testing.assert_close(dw, seed.double().sum(0).float(), atol=0, rtol=0)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("active", [False, True])
def test_reuse_saved_output(active, fresh_triton_cache):
    @triton.jit
    def kernel(x, y, z, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        e = tl.exp(tl.load(x + i))
        tl.store(y + i, e)
        tl.store(z + i, e * e)

    x = torch.linspace(-2, 2, 256, device="cuda")
    y, z, dx = [torch.empty_like(x) for _ in range(3)]
    kernel[(4,)](x, y, z, BLOCK=64)
    dy = torch.randn_like(y)
    dz = torch.randn_like(z)
    before = [v.clone() for v in (y, dy, dz)]
    reverse = autodiff(kernel, fast_math=True, zeroed_grad_args="x", saved_output_args="y")
    output = Duplicated(y, dy) if active else Const(y)
    args = (Duplicated(x, dx), output, DuplicatedNoNeed.from_seed(dz))
    for _ in range(2):
        dx.zero_()
        k = reverse[lambda meta: (256 // meta["BLOCK"],)](*args, BLOCK=64)
        assert "math.exp" not in k.asm["ttir"]
        assert k.asm["ttir"].count("tt.store ") == 1
        assert not getattr(k.metadata, "global_scratch_size", 0)
        for a, b in zip((y, dy, dz), before, strict=True):
            assert torch.equal(a, b)
        torch.testing.assert_close(dx, x.exp() * ((dy if active else 0) + 2 * x.exp() * dz))

    for alias in (Const(x), Duplicated(y, dx), Duplicated(y, y)):
        with pytest.raises(ValueError, match="disjoint"):
            reverse[(4,)](args[0], alias, args[2], BLOCK=64)
    # The ordinary specialization must still materialize y after a cache hit.
    y.zero_()
    dx.zero_()
    ordinary = autodiff(kernel, fast_math=True, zeroed_grad_args="x")
    ordinary[(4,)](*args, BLOCK=64)
    torch.testing.assert_close(y, x.exp())


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_mixed_saved_outputs(fresh_triton_cache):
    @triton.jit
    def kernel(x, e, y, z, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(x + i)
        term = tl.exp(value)
        tl.store(e + i, term)
        tl.store(y + i, value * value)
        tl.store(z + i, term * value)

    x = torch.linspace(-1, 1, 256, device="cuda")
    e, y, z = [torch.empty_like(x) for _ in range(3)]
    dx = torch.zeros_like(x)
    kernel[(4,)](x, e, y, z, BLOCK=64)
    dy, dz = torch.randn_like(x), torch.randn_like(x)
    before = [t.clone() for t in (e, y, dy, dz)]
    reverse = autodiff(kernel, fast_math=True, zeroed_grad_args=("x",), saved_output_args=("e", "y"))
    k = reverse[(4,)](Duplicated(x, dx), Const(e), Duplicated(y, dy), DuplicatedNoNeed.from_seed(dz), BLOCK=64)
    assert "math.exp" not in k.asm["ttir"]
    assert k.asm["ttir"].count("tt.store ") == 1
    torch.testing.assert_close(dx, dy * (x + x) + dz * x.exp() * (1 + x))
    for t, original in zip((e, y, dy, dz), before, strict=True):
        assert torch.equal(t, original)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8])
@pytest.mark.parametrize("early_exit,saved", [(False, False), (True, False), (False, True)])
def test_reverse_masked_rows(mask_dtype, early_exit, saved, fresh_triton_cache):
    @triton.jit
    def rows(x, y, valid, stride, N: tl.constexpr, BLOCK: tl.constexpr, SKIP: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        keep = tl.load(valid + row) != 0
        if SKIP:
            if not keep:
                return
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(x + row * stride + i, i < N, 0.)
        value = a * a
        if not SKIP:
            value = tl.where(keep, value, 0.)
        tl.store(y + row * stride + i, value, i < N)

    # One program owns each tile, even when some rows return before
    # touching it. Skipped rows must retain their initial zero gradients.
    n, block = 259, 128
    gen = torch.Generator(device="cuda").manual_seed(1)
    x, seed = [torch.randn(5, n, device="cuda", generator=gen) for _ in range(2)]
    valid = torch.tensor([True, False, True, False, True], device="cuda", dtype=mask_dtype)
    grid = (x.shape[0], triton.cdiv(n, block))
    args = (x.stride(0), n, block, early_exit)
    y = torch.zeros_like(x)
    rows[grid](x, y, valid, *args)
    original, incoming = y.clone(), seed.clone()
    reverse = autodiff(rows, fast_math=True, zeroed_grad_args="x", saved_output_args=("y",) if saved else ())
    output = Duplicated(y, seed) if saved else DuplicatedNoNeed.from_seed(seed)
    for _ in range(2):
        dx = torch.zeros_like(x)
        kernel = reverse[grid](Duplicated(x, dx), output, Const(valid), *args)
        assert "tt.atomic_rmw" not in kernel.asm["ttir"]
        torch.testing.assert_close(dx, torch.where(valid[:, None].bool(), 2 * x * incoming, 0.))
        assert torch.equal(y, original) and torch.equal(seed, incoming)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_saved_output_normalization(fresh_triton_cache):
    @triton.jit
    def normalizer(x, y):
        row = tl.program_id(0)
        values = tl.load(x + row * 128 + tl.arange(0, 128))
        m = tl.max(values, 0)
        empty = m == -float("inf")
        shift = tl.where(empty, 0., m)
        denom = tl.where(empty, 1., tl.sum(tl.exp(values - shift), 0))
        tl.store(y + row, tl.where(empty, -float("inf"), tl.log(denom) + m))

    x = torch.randn((4, 128), device="cuda")
    x[1:, :] = -float("inf")
    x[1, :2], x[2, :2] = 1.e8, -1.e8
    y = torch.empty(4, device="cuda")
    dy = torch.tensor([0.5, 1., -1., 2.], device="cuda")
    normalizer[(4,)](x, y)
    expected = torch.zeros_like(x)
    expected[:3] = (dy[:3, None] * x[:3].double().softmax(1)).float()
    saved, incoming = y.clone(), dy.clone()
    dx = torch.zeros_like(x)
    reverse = autodiff(normalizer, fast_math=True, zeroed_grad_args=("x",), saved_output_args=("y",))
    k = reverse[(4,)](Duplicated(x, dx), Duplicated(y, dy))
    assert k.asm["ttir"].count('"tt.reduce"') == 1
    assert "arith.maxnumf" not in k.asm["ttir"]
    torch.testing.assert_close(dx, expected)
    assert torch.equal(y, saved) and torch.equal(dy, incoming)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_saved_output_rejects_inplace(fresh_triton_cache):
    @triton.jit
    def update(x, y):
        i = tl.arange(0, 64)
        tl.store(y + i, tl.load(y + i) + tl.load(x + i))

    x = torch.randn(64, device="cuda")
    y = torch.randn_like(x)
    original = y.clone()
    reverse = autodiff(update, saved_output_args=("y",))
    with pytest.raises(RuntimeError, match="write-only saved output"):
        reverse[(1,)](Duplicated(x, torch.zeros_like(x)), Duplicated(y, torch.ones_like(y)))
    assert torch.equal(y, original)


@pytest.mark.parametrize("output_activity", ["enzyme_dup", "enzyme_dupnoneed"])
def test_reverse_autodiff_module_and_launcher_signature(output_activity):
    spec = _DiffSpec("ReverseModeCombined", ("x", "scale", "out", "BLOCK"),
                     ("enzyme_dup", "enzyme_const", output_activity, "enzyme_const"), ("x", "scale", "out"),
                     "test-version", None, False)
    ttir = "module { tt.func public @kernel(%x: !tt.ptr<f32>, %scale: f32, %out: !tt.ptr<f32>) { tt.return } }"
    module, options = _build_enzyme_module(ttir, "kernel", ("*fp32", "fp32", "*fp32"), spec, spec.arg_activities[:3])
    assert module == ttir
    assert options == (f"infn=kernel outfn=revdiffekernel argTys=enzyme_dup,enzyme_const,{output_activity} "
                       "mode=ReverseModeCombined")
    if output_activity == "enzyme_dupnoneed":
        regular = replace(spec, arg_activities=("enzyme_dup", "enzyme_const", "enzyme_dup", "enzyme_const"))
        assert _pipeline_cache_key(regular) != _pipeline_cache_key(spec)
    forward = replace(spec, mode="ForwardMode")

    def pipeline(s):
        return s.pipeline("revdiffekernel", ("*fp32", "fp32", "*fp32"), s.arg_activities[:3])

    assert pipeline(spec) == ("enzyme-triton-opt,enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,"
                              "canonicalize,enzyme-triton-opt{function=revdiffekernel "
                              "tensor-core-reduce=true},lower-enzyme-triton,canonicalize")
    assert pipeline(forward) == ("enzyme-triton-opt,enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,"
                                 "canonicalize,enzyme-triton-opt")
    assert pipeline(replace(spec, pass_pipeline="enzyme-wrap{...}")) == "enzyme-wrap{...}"
    assert _pipeline_cache_key(spec) != _pipeline_cache_key(forward)
    # An explicit Enzyme-only pipeline bypasses the native TTIR optimizer.
    assert _pipeline_cache_key(spec) != _pipeline_cache_key(replace(spec, pass_pipeline=pipeline(spec)))
    compiled = SimpleNamespace(src=SimpleNamespace(
        signature={"x": "*fp32", "scale": "fp32", "out": "*fp32", "BLOCK": "constexpr"}))
    for _ in range(2):
        names = _AutodiffKernel._patch_launcher_signature(compiled, dict(zip(spec.arg_names, spec.arg_activities)),
                                                          spec.runtime_arg_names)
        assert names == spec.runtime_arg_names
        assert compiled.src.signature == {0: "*fp32", 1: "*fp32", 2: "fp32", 3: "*fp32", 4: "*fp32"}


@pytest.mark.parametrize("mode, missing", [
    ("ForwardMode", "enzyme-triton-opt"),
    ("ReverseModeCombined", "enzyme-triton-opt"),
    ("ReverseModeCombined", "lower-enzyme-triton"),
])
def test_missing_default_pass_requires_pinned_wheel(monkeypatch, mode, missing):
    pointers = ("x", "out")
    spec = _DiffSpec(mode, pointers, ("enzyme_dup", "enzyme_dup"), pointers, "old-version", (1,), False)
    module = Mock()
    module.str_nodebug.return_value = (
        "module { tt.func public @kernel(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>) { tt.return } }")
    module.get_entry_func_name.return_value = "kernel"
    module.get_function_signature.return_value = ("*f32", "*f32")
    run = Mock(side_effect=ValueError(f"'{missing}' does not refer to a registered pass or pass pipeline"))
    monkeypatch.setattr(vtc._autodiff, "_load_enzyme", lambda: SimpleNamespace(run_pass_pipeline=run))
    with pytest.raises(RuntimeError, match="scripts/install_enzyme.py") as error:
        vtc._autodiff._run_enzyme(module, spec)
    assert missing in str(error.value)
    run.assert_called_once()


@pytest.mark.parametrize("activity", ["enzyme_dup", "enzyme_dupnoneed"])
def test_reverse_autodiff_rejects_active_scalar(activity):
    spec = _DiffSpec("ReverseModeCombined", ("x", ), (activity, ), ("x", ), "test-version", None, False)
    with pytest.raises(TypeError, match="Use Const for scalar arguments"):
        _build_enzyme_module("", "kernel", ("fp32", ), spec, spec.arg_activities)
    with pytest.raises(RuntimeError, match="activity/signature mismatch"):
        _build_enzyme_module("", "kernel", ("*fp32", ), spec, ())


@pytest.mark.parametrize("annotation", [Duplicated, DuplicatedNoNeed])
def test_reverse_autodiff_launch_arguments(monkeypatch, annotation):
    ad = vtc._autodiff
    from triton.runtime.driver import driver

    @triton.jit
    def kernel(x, scale, output, stride, BLOCK: tl.constexpr):
        pass

    x, dx, output, seed = (object() for _ in range(4))
    launches = []
    compiled = SimpleNamespace(
        src=SimpleNamespace(
            signature={"x": "*fp32", "scale": "fp32", "output": "*fp32", "stride": "constexpr", "BLOCK": "constexpr"}),
        function="function", metadata=SimpleNamespace(global_scratch_size=0, vtc_unused_outputs=["output"]),
        packed_metadata="metadata",
        launch_metadata=lambda *args: None,
        run=lambda *args: launches.append(args))
    binder = lambda *args, **kwargs: (None, [("*fp32", None), ("fp32", None), ("*fp32", None), ("constexpr", 1),
                                             ("constexpr", 128)], None)
    monkeypatch.setattr(kernel, "device_caches", {0: (binder, )})
    monkeypatch.setattr(driver, "_active",
                        SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda device: 42))
    monkeypatch.setattr(ad, "_load_enzyme", lambda: None)
    monkeypatch.setattr(ad, "_enzyme_version", lambda: "test-version")
    monkeypatch.setattr(ad, "_noalias_args", lambda *args: (0, 3))
    original_hook = triton.knobs.runtime.add_stages_inspection_hook

    def compile_kernel(*args, **kwargs):
        assert args == (x, 2.0, output, 1, 128)
        assert kwargs["warmup"]
        assert triton.knobs.runtime.add_stages_inspection_hook is not original_hook
        return compiled

    monkeypatch.setattr(kernel, "run", compile_kernel)
    diff = autodiff(kernel)
    grid = lambda meta: (meta["BLOCK"] // 128, )
    args = (Duplicated(x, dx), Const(2.0), annotation(output, seed), Const(1))
    assert diff.warmup(*args, grid=grid, BLOCK=128) is compiled
    assert not launches
    for _ in range(2):
        diff[grid](*args, BLOCK=128)
        assert launches[-1][:6] == (1, 1, 1, 42, "function", "metadata")
        assert launches[-1][9:] == (x, dx, 2.0, output, seed)
        assert triton.knobs.runtime.add_stages_inspection_hook is original_hook
    with pytest.raises(TypeError, match="cannot differentiate constexpr argument 'stride'"):
        diff[grid](*args[:3], Duplicated(1, 1), BLOCK=128)
    with pytest.raises(TypeError, match="cannot differentiate scalar 'scale'"):
        diff[grid](args[0], annotation(2.0, 1.0), *args[2:], BLOCK=128)
    if annotation is DuplicatedNoNeed:
        del compiled.metadata.vtc_unused_outputs
        with pytest.raises(RuntimeError, match="still used"):
            diff[grid](*args, BLOCK=128)
        monkeypatch.setattr(ad, "_noalias_args", lambda *args: (0,))
        with pytest.raises(RuntimeError, match="disjoint"):
            diff[grid](*args, BLOCK=128)
        assert len(launches) == 2


@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("mode", ["ForwardMode", "ReverseModeCombined"])
def test_autodiff_compile(mode, fresh_triton_cache):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def scaled_square(x, scale, output, n_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        value = tl.load(x + offsets, mask, other=0)
        tl.store(output + offsets, scale * value * value, mask)

    diff = autodiff(scaled_square) if mode == "ReverseModeCombined" else fwddiff(scaled_square)
    spec = _DiffSpec(diff._mode, tuple(scaled_square.arg_names),
                     ("enzyme_dup", "enzyme_const", "enzyme_dup", "enzyme_const", "enzyme_const"),
                     ("x", "scale", "output", "n_elements"), _enzyme_version(), None, False)
    source = ASTSource(scaled_square, signature={"x": "*fp32", "scale": "fp32", "output": "*fp32", "n_elements": "i32"},
                       constexprs={"BLOCK": 128})
    with _autodiff_pipeline(spec):
        compiled = triton.compile(source, target=GPUTarget("cuda", 80, 32))
    ttir = compiled.asm["ttir"]
    if mode == "ReverseModeCombined":
        assert "tt.func public @revdiffescaled_square" in ttir
        assert "tt.atomic_rmw fadd" in ttir
        assert "atom.global" in compiled.asm["ptx"] or "red.global" in compiled.asm["ptx"]
    else:
        assert "tt.func public @fwddiffescaled_square" in ttir
    assert ttir.count("tt.store") == 2
    assert "enzyme." not in ttir


@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("mode", ["ForwardMode", "ReverseModeCombined"])
@pytest.mark.parametrize("fast_math", [False, True])
def test_optimized_softmax_compile(mode, fast_math, fresh_triton_cache):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def softmax(x, out):
        offsets = tl.arange(0, 128)
        value = tl.load(x + offsets)
        numer = tl.exp(value - tl.max(value, 0))
        tl.store(out + offsets, numer / tl.sum(numer, 0))

    names = ("x", "out")
    source = ASTSource(softmax, signature=dict.fromkeys(names, "*fp32"))
    diff = autodiff(softmax, mode=mode, fast_math=fast_math)
    output = "enzyme_dup" if mode == "ForwardMode" else "enzyme_dupnoneed"
    spec = _DiffSpec(mode, names, ("enzyme_dup", output), names, _enzyme_version(), None, False, opt=diff._opt)
    with _autodiff_pipeline(spec):
        binary = triton.compile(source, target=GPUTarget("cuda", 80, 32))
    ttir = binary.asm["ttir"]
    if mode == "ReverseModeCombined":
        assert binary.metadata.vtc_unused_outputs == ["out"]
    # Detaching removes the two reductions for the derivative of max.
    assert ttir.count('"tt.reduce"') == (3 if fast_math else 5)
    # In reverse only the seed-clearing store remains.
    assert ttir.count("tt.store") == (2 if mode == "ForwardMode" else 1)
    assert "enzyme." not in ttir


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("two_tiles, fast_math, active_eps, return_inv", [
    (False, False, False, True),
    (False, True, False, False),
    (True, True, False, False),
    (True, True, False, True),
    (True, True, True, True),
])
def test_forward_widened_rms(two_tiles, fast_math, active_eps, return_inv, fresh_triton_cache):
    @triton.jit
    def rms(x, eps, y, inv, width, TWO_TILES: tl.constexpr):
        row = tl.program_id(0)
        k = tl.arange(0, 64)
        offset = row * width + k
        u = tl.load(x + offset, k < 63, 0.).to(tl.float64)
        total = tl.sum(u * u, 0)
        if TWO_TILES:
            v = tl.load(x + offset + 63, k < 63, 0.).to(tl.float64)
            total += tl.sum(v * v, 0)
        r = tl.rsqrt(total / width.to(tl.float64) + tl.load(eps + row).to(tl.float64))
        tl.store(y + offset, u * r, k < 63)
        if TWO_TILES:
            tl.store(y + offset + 63, v * r, k < 63)
        if inv is not None:
            tl.store(inv + row, r)

    torch.manual_seed(42)
    width = 126 if two_tiles else 63
    x, dx = torch.randn(2, 4, width, device="cuda")
    # Exercise masking, zero rows and scales whose squares escape FP32.
    x *= x.new_tensor([0., 1., 1e-30, 1e30])[:, None]
    eps = x.new_tensor([1e-6, 1e-6, 0., 0.])
    deps = x.new_tensor([1., -1., 0., 0.])
    y, dy = torch.empty(2, 4, width, device="cuda", dtype=torch.float64)
    inv, dinv = torch.empty(2, 4, device="cuda", dtype=torch.float64)
    eps_arg = Duplicated(eps, deps) if active_eps else Const(eps)
    inv_arg = Duplicated(inv, dinv) if return_inv else None
    binary = fwddiff(rms, fast_math=fast_math)[(4,)](
        Duplicated(x, dx), eps_arg, Duplicated(y, dy), inv_arg, width, TWO_TILES=two_tiles)
    r = (x.double().square().mean(1) + eps).rsqrt()
    dot = (x.double() * dx.double()).mean(1)
    if active_eps:
        dot += deps.double() * 0.5
    dr = -dot * r.pow(3)
    torch.testing.assert_close(y, x * r[:, None], rtol=2e-13, atol=0.)
    torch.testing.assert_close(dy, dx * r[:, None] + x * dr[:, None], rtol=2e-12, atol=0.)
    if return_inv:
        torch.testing.assert_close(inv, r, rtol=2e-13, atol=0.)
        torch.testing.assert_close(dinv, dr, rtol=2e-13, atol=0.)
    ttir = binary.asm["ttir"]
    if fast_math and not active_eps:
        assert ttir.count('"tt.reduce"') == 1
        assert ttir.count("math.rsqrt ") == 1
        assert ttir.count("arith.divf ") == 1
    else:
        assert ttir.count('"tt.reduce"') == (4 if two_tiles else 2)
        assert ttir.count("arith.divf ") == 3


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("mode", ["ForwardMode", "ReverseModeCombined"])
def test_fp64_sigmoid(mode, fresh_triton_cache):
    @triton.jit
    def sigmoid(x, y):
        i = tl.arange(0, 128)
        a = tl.load(x + i)
        pos = a >= 0.
        z = tl.exp(tl.where(pos, -a, a))
        tl.store(y + i, tl.where(pos, 1. / (1. + z), z / (1. + z)))

    # At +50 the primal rounds to one. The stable slope is still positive.
    x = torch.tensor([-50., -3., -1., -0., 0., 1., 3., 50.], device="cuda", dtype=torch.float64).repeat(16)
    z = torch.exp(-x.abs())
    slope = z / (1 + z).square()
    y, seed = torch.empty_like(x), torch.linspace(-2, 2, x.numel(), device=x.device, dtype=x.dtype)
    derivative = torch.zeros_like(x)
    diff = autodiff(sigmoid, mode=mode, fast_math=True)
    dx, dy = (seed, derivative) if mode == "ForwardMode" else (derivative, seed.clone())
    binary = diff[(1,)](Duplicated(x, dx), Duplicated(y, dy))
    torch.testing.assert_close(y, torch.sigmoid(x), rtol=2e-14, atol=0.)
    torch.testing.assert_close(derivative, seed * slope, rtol=2e-14, atol=0.)
    assert binary.asm["ttir"].count("math.exp ") == 1
    assert binary.asm["ttir"].count("arith.divf ") == 1


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("width, fast_math", [(2, False), (2, True), (3, True), (8, True)])
def test_forward_padded_dot(width, fast_math, fresh_triton_cache):
    @triton.jit
    def short_dot(x, y, bias, out, D: tl.constexpr):
        i, j, k = tl.arange(0, 16), tl.arange(0, 32), tl.arange(0, 16)
        a = tl.load(x + i[:, None] * D + k[None, :], (i[:, None] < 13) & (k[None, :] < D), 0.)
        b = tl.load(y + j[None, :] * D + k[:, None], (j[None, :] < 29) & (k[:, None] < D), 0.)
        offset = i[:, None] * 32 + j[None, :]
        tl.store(out + offset, tl.dot(a, b, tl.load(bias + offset), input_precision="ieee"))

    torch.manual_seed(42)
    x, dx = torch.randn(2, 16, width, device="cuda")
    y, dy = torch.randn(2, 32, width, device="cuda")
    bias, dbias = torch.randn(2, 16, 32, device="cuda")
    out, dout = torch.empty_like(bias), torch.empty_like(bias)
    diff = fwddiff(short_dot, fast_math=fast_math)
    binary = diff[(1,)](Duplicated(x, dx), Duplicated(y, dy), Duplicated(bias, dbias),
                        Duplicated(out, dout), width)
    # The padded output rows/columns must still receive the bias and its direction.
    ref, dref = bias.double(), dbias.double()
    a, da, b, db = x[:13].double(), dx[:13].double(), y[:29].double(), dy[:29].double()
    ref[:13, :29] += a @ b.T
    dref[:13, :29] += da @ b.T + a @ db.T
    torch.testing.assert_close(out, ref.float())
    torch.testing.assert_close(dout, dref.float())
    assert binary.asm["ttir"].count("tt.dot ") == (0 if fast_math and width <= 4 else 3)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("fast_math, active_mass", [(False, False), (True, False), (True, True)])
def test_forward_online_attention(fast_math, active_mass, fresh_triton_cache):
    @triton.jit
    def attention(x, v, offsets, out, lse, raw_mass):
        r = tl.arange(0, 16)
        peak = tl.full((16,), -float("inf"), tl.float32)
        mass = tl.full((16,), 0., tl.float32)
        acc = tl.full((16, 16), 0., tl.float32)
        i = 0
        while i < 3:
            j = tl.load(offsets + i)
            end = tl.load(offsets + i + 1)
            while j < end:
                k = j + tl.arange(0, 16)
                s = tl.load(x + r[:, None] * 48 + k[None, :])
                tile = tl.load(v + k[:, None] * 16 + r[None, :])
                valid = (r[:, None] > 1) | ((r[:, None] == 1) & (k[None, :] >= 16))
                s = tl.where(valid, s, -float("inf"))
                high = tl.maximum(peak, tl.max(s, 1))
                shift = tl.where(high == -float("inf"), 0., high)
                alpha = tl.exp(peak - shift)
                p = tl.exp(s - shift[:, None])
                acc = tl.dot(p.to(tl.float16), tile, acc * alpha[:, None])
                mass = mass * alpha + tl.sum(p, 1)
                peak = high
                j += 16
            i += 1
        safe = tl.where(mass == 0., 1., mass)
        tl.store(out + r[:, None] * 16 + r[None, :], acc * (1. / safe)[:, None])
        tl.store(lse + r, peak + tl.log(safe))
        tl.store(raw_mass + r, mass)

    # Include an empty interval, a fully masked row and an empty first tile.
    torch.manual_seed(42)
    offsets = torch.tensor([0, 16, 16, 48], device="cuda", dtype=torch.int32)
    x, dx = torch.randn(2, 16, 48, device="cuda")
    v, dv = torch.randn(2, 48, 16, device="cuda", dtype=torch.float16)
    y, dy = torch.empty(2, 16, 16, device="cuda")
    lse, dlse, mass, dmass = torch.empty(4, 16, device="cuda")
    dest = Duplicated(mass, dmass) if active_mass else Const(mass)
    binary = fwddiff(attention, fast_math=fast_math)[(1,)](
        Duplicated(x, dx), Duplicated(v, dv), Const(offsets), Duplicated(y, dy), Duplicated(lse, dlse), dest)
    assert binary.asm["ttir"].count('"tt.reduce"') == (3 if fast_math and not active_mass else 5)

    s = x.double()
    s[0] = -torch.inf
    s[1, :16] = -torch.inf
    peak, index = s.max(1, keepdim=True)
    w = (s - peak).exp().nan_to_num()
    p = s.softmax(1).nan_to_num()
    dlog = (p * dx).sum(1)
    dp = p * (dx - dlog[:, None])
    torch.testing.assert_close(y, (p @ v.double()).float(), atol=5e-4, rtol=1e-3)
    torch.testing.assert_close(dy, (dp @ v.double() + p @ dv.double()).float(), atol=1e-3, rtol=2e-3)
    torch.testing.assert_close(lse, s.logsumexp(1).float())
    torch.testing.assert_close(dlse[1:], dlog[1:].float())
    torch.testing.assert_close(mass, w.sum(1).float())
    if active_mass:
        torch.testing.assert_close(dmass, (w * (dx - dx.gather(1, index))).sum(1).float())


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("fast_math, expose, dtype", [
    (False, False, torch.float32),
    (True, False, torch.float32),
    (True, True, torch.float32),
    (True, False, torch.float16),
    (True, False, torch.bfloat16),
])
def test_reverse_masked_attention(fast_math, expose, dtype, fresh_triton_cache):
    @triton.jit(do_not_specialize=["rows"])
    def attention(x, v, out, lse, rows, EXPOSE: tl.constexpr):
        r = tl.arange(0, 16)
        live = r < rows
        peak = tl.full((16,), -float("inf"), tl.float32)
        mass = tl.full((16,), 0., tl.float32)
        acc = tl.full((16, 16), 0., tl.float32)
        for start in range(0, 43, 16):
            j = start + tl.arange(0, 16)
            s = tl.load(x + r[:, None] * 48 + j[None, :], j[None, :] < 43, -float("inf"))
            tile = tl.load(v + j[:, None] * 16 + r[None, :], j[:, None] < 43, 0.)
            high = tl.maximum(peak, tl.max(s, 1))
            alpha = tl.exp(peak - high)
            w = tl.exp(s - high[:, None])
            mass = mass * alpha + tl.sum(w, 1)
            acc = tl.dot(w.to(tile.dtype), tile, acc * alpha[:, None], input_precision="tf32x3")
            peak = high
        safe = tl.where(live, mass, 1.)
        tl.store(out + r[:, None] * 16 + r[None, :], acc / safe[:, None], live[:, None] & (r[None, :] < 13))
        if EXPOSE:
            tl.store(lse + r, peak + tl.log(safe))
        else:
            tl.store(lse + r, peak + tl.log(safe), live)

    # Without the LSE store mask the inactive lanes expose the maximum.
    # Its derivative must survive even though the quotient is masked.
    reverse = autodiff(attention, fast_math=fast_math, strong_zero=True)
    gen = torch.Generator().manual_seed(121)
    dx = torch.full((16, 48), 0.25, device="cuda")
    dv = torch.full((48, 16), -0.125, device="cuda", dtype=dtype)
    gx, gv = dx.cpu().double(), dv.cpu().double()
    previous = None
    for rows in (11, 7):
        x = torch.randn((16, 48), generator=gen)
        v = torch.randn((48, 16), generator=gen).to(dtype)
        x[0, 2] = x[0, 39] = 8.
        x[:, 43:] = v[43:, :] = float("nan")
        dy = torch.randn((16, 16), generator=gen)
        dl = torch.randn(16, generator=gen)
        a, b = (t.double().requires_grad_() for t in (x[:, :43], v[:43]))
        y = a[:rows].softmax(1) @ b[:, :13]
        z = a[:rows].logsumexp(1)
        if expose:
            z = torch.cat([z, a[rows:].max(1).values])
        ga, gb = torch.autograd.grad((y, z), (a, b), (dy[:rows, :13].double(), dl[:len(z)].double()))
        gx[:, :43] += ga
        gv[:43] += gb
        sy, sl = dy.cuda(), dl.cuda()
        kernel = reverse[(1,)](Duplicated(x.cuda(), dx), Duplicated(v.cuda(), dv),
                               DuplicatedNoNeed.from_seed(sy), DuplicatedNoNeed.from_seed(sl),
                               rows, expose, num_warps=1, num_stages=1)
        assert previous is None or previous is kernel
        previous = kernel
        assert torch.equal(sy.cpu(), dy) and torch.equal(sl.cpu(), dl)
        # Narrow weights and the two additions to the V gradient round
        # to the element type. Compare both derivatives with FP64.
        tol = {torch.float32: 3e-6, torch.float16: 1e-3, torch.bfloat16: 5e-3}[dtype]
        for actual, expected in ((dx, gx), (dv, gv)):
            error = actual.cpu().double() - expected
            assert error.norm() <= tol * expected.norm()
            assert error.abs().max() <= 2 * tol * expected.abs().max()
        assert torch.all(dx[:, 43:] == 0.25) and torch.all(dv[43:] == -0.125)
        assert kernel.asm["ttir"].count('"tt.reduce"') == (3 if fast_math and not expose else 6)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("return_peak", [False, True])
def test_forward_online_logsumexp(return_peak, fresh_triton_cache):
    @triton.jit
    def normalize(x, out, peak):
        rows = tl.arange(0, 16)
        maximum = tl.full((16,), -float("inf"), tl.float32)
        mass = tl.full((16,), 0., tl.float32)
        for start in range(0, 75, 32):
            j = start + tl.arange(0, 32)
            tile = tl.load(x + rows[:, None] * 75 + j[None, :], j[None, :] < 75, -float("inf"))
            high = tl.maximum(maximum, tl.max(tile, 1))
            mass = mass * tl.exp(maximum - high) + tl.sum(tl.exp(tile - high[:, None]), 1)
            maximum = high
        tl.store(out + rows, (1. - maximum) - tl.log(mass))
        if peak is not None:
            tl.store(peak + rows, maximum)

    torch.manual_seed(42)
    x, dx = torch.randn(2, 16, 75, device="cuda")
    out, dout, peak, dpeak = torch.empty(4, 16, device="cuda")
    last = Duplicated(peak, dpeak) if return_peak else None
    binary = fwddiff(normalize, fast_math=True)[(1,)](Duplicated(x, dx), Duplicated(out, dout), last)
    torch.testing.assert_close(out, (1. - x.double().logsumexp(1)).float())
    torch.testing.assert_close(dout, -(x.double().softmax(1) * dx.double()).sum(1).float())
    if return_peak:
        torch.testing.assert_close(peak, x.amax(1))
        torch.testing.assert_close(dpeak, dx.gather(1, x.argmax(1, keepdim=True)).squeeze(1))
    else:
        # The maximum, the mass and its tangent each need one reduction.
        assert binary.asm["ttir"].count('"tt.reduce"') == 3


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log_softmax(fast_math, dtype, fresh_triton_cache):
    @triton.jit
    def log_softmax(x, y):
        i = tl.arange(0, 32)
        value = tl.load(x + i)
        z = value - tl.max(value, 0)
        tl.store(y + i, z - tl.log(tl.sum(tl.exp(z), 0)))

    x = torch.linspace(-3, 3, 32, dtype=dtype, device="cuda")
    seed = torch.linspace(0, 1, 32, dtype=dtype, device="cuda")
    y, dy, dx = torch.empty_like(x), torch.empty_like(x), torch.zeros_like(x)
    fwd = fwddiff(log_softmax, fast_math=fast_math)
    jvp = fwd[(1,)](Duplicated(x, seed), Duplicated(y, dy))
    p = x.softmax(0)
    torch.testing.assert_close(y, x.log_softmax(0))
    torch.testing.assert_close(dy, seed - (seed * p).sum())

    rev = autodiff(log_softmax, fast_math=fast_math)
    vjp = rev[(1,)](Duplicated(x, dx), DuplicatedNoNeed(y, seed.clone()))
    torch.testing.assert_close(dx, seed - p * seed.sum())
    for binary in (jvp, vjp):
        ttir = binary.asm["ttir"]
        assert ttir.count('"tt.reduce"') == (3 if fast_math else 5)
        assert "enzymexla_tt_ext" not in ttir


@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_autodiff_reuses_softmax_division(fresh_triton_cache):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def weighted_sum(q, k, v, out, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        prob = tl.softmax(tl.load(q) * tl.load(k + i))
        tl.store(out, tl.sum(prob * tl.load(v + i), axis=0))

    pointers = ("q", "k", "v", "out")
    source = ASTSource(weighted_sum, signature=dict.fromkeys(pointers, "*fp32"), constexprs={"BLOCK": 16})
    spec = _DiffSpec("ReverseModeCombined", tuple(weighted_sum.arg_names),
                     ("enzyme_dup", "enzyme_const", "enzyme_const", "enzyme_dup", "enzyme_const"),
                     pointers, _enzyme_version(), None, False)
    with _autodiff_pipeline(spec):
        ttir = triton.compile(source, target=GPUTarget("cuda", 80, 32)).asm["ttir"]
    divisions = [line.split("arith.divf ")[1].split(" :")[0] for line in ttir.splitlines() if "arith.divf " in line]
    assert len(divisions) == len(set(divisions))


def test_scratch_allocator_restored_on_failure():
    from triton.runtime import _allocation

    original = _allocation.NullAllocator()
    token = _allocation._allocator.set(original)
    try:
        with pytest.raises(RuntimeError, match="launch failed"):
            with _scratch_allocator(0):
                assert _allocation._allocator.get() is not original
                raise RuntimeError("launch failed")
        assert _allocation._allocator.get() is original
    finally:
        _allocation._allocator.reset(token)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_reverse_duplicated_no_need_masked_output(fresh_triton_cache, monkeypatch):
    @triton.jit
    def square(y, x, n):
        offsets = tl.arange(0, 64)
        value = tl.load(x + offsets)
        tl.store(y + offsets, value * value, offsets < n)

    x = torch.arange(64, device="cuda", dtype=torch.float32)
    y = torch.full_like(x, -1)
    dx, seed = torch.zeros_like(x), torch.ones_like(y)
    reverse = autodiff(square)
    args = DuplicatedNoNeed(y, seed), Duplicated(x, dx), 43
    pipeline = Mock(wraps=_autodiff_pipeline)
    monkeypatch.setattr(vtc._autodiff, "_autodiff_pipeline", pipeline)
    omitted = reverse[(1,)](*args)
    # The output primal is unused, but gradient motion still needs the seed.
    opt = pipeline.call_args.args[0].opt
    assert opt.gradient_grid.args == (1, 3)
    assert opt.gradient_grid.zeroed_args == ()
    assert opt.noalias_args == (2,)
    assert omitted.metadata.vtc_unused_outputs == ["y"]
    # Only the seed clear and the ordinary FP32 gradient update remain.
    assert omitted.asm["ttir"].count("tt.store") == 2
    assert "tt.atomic_rmw" not in omitted.asm["ttir"]
    torch.testing.assert_close(y, torch.full_like(y, -1))
    torch.testing.assert_close(dx, torch.where(x < 43, 2 * x, 0.0))
    torch.testing.assert_close(seed, (x >= 43).float())
    seed.fill_(1)
    normal = reverse[(1,)](Duplicated(y, seed), *args[1:])
    assert normal is not omitted
    assert normal.asm["ttir"].count("tt.store") == 3
    torch.testing.assert_close(dx, torch.where(x < 43, 4 * x, 0.0))
    torch.testing.assert_close(y, torch.where(x < 43, x * x, -1.0))
    for alias in (x, dx, seed):
        with pytest.raises(RuntimeError, match="disjoint"):
            reverse[(1,)](DuplicatedNoNeed(alias.view_as(y), seed), *args[1:])


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_saved_output_segmented_gather(fresh_triton_cache):
    @triton.jit
    def mix(x, weight, y):
        i = tl.program_id(0) * 64 + tl.arange(0, 64)
        current = tl.load(x + i).to(tl.float32)
        prev = tl.load(x + i - 32, i % 96 >= 32, other=0.).to(tl.float32)
        scale = tl.load(weight + i % 32).to(tl.float32)
        tl.store(y + i, current + prev * scale)

    # The second segment starts halfway through the middle program.
    x = torch.randn((2, 3, 32), device="cuda", dtype=torch.float16)
    weight = torch.arange(-16, 16, device=x.device, dtype=x.dtype) / 16
    dy = torch.arange(x.numel(), device=x.device, dtype=x.dtype).reshape_as(x) % 29 - 14
    y = torch.empty_like(x)
    mix[(3,)](x, weight, y)
    saved, seed = y.clone(), dy.clone()
    expected = seed.clone()
    expected[:, :-1] += seed[:, 1:] * weight
    reverse = autodiff(mix, fast_math=True, zeroed_grad_args=("x",), saved_output_args=("y",))
    for _ in range(2):
        dx = torch.zeros_like(x)
        compiled = reverse[(3,)](Duplicated(x, dx), Const(weight), Duplicated(y, dy))
        assert "tt.atomic_rmw" not in compiled.asm["ttir"]
        assert torch.equal(y, saved)
        assert torch.equal(dy, seed)
        torch.testing.assert_close(dx, expected)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_masked_final_chunk_does_not_reach_next_batch(fresh_triton_cache):
    @triton.jit
    def chunks(x, y, length, stride, heads):
        start = tl.program_id(1) * 64
        lanes = tl.arange(0, 64)
        valid = lanes < min(64, length - start)
        offset = tl.program_id(0) * stride + (start + lanes) * heads + tl.program_id(2)
        v = tl.load(x + offset, valid, 0.)
        tl.store(y + offset, 2 * v, valid)

    reverse = autodiff(chunks, zeroed_grad_args="x")
    gen = torch.Generator(device="cuda").manual_seed(34)
    for n in (103, 67):
        x = torch.randn(2, n, 5, device="cuda", dtype=torch.bfloat16, generator=gen)
        seed = torch.randn_like(x)
        incoming = seed.clone()
        for _ in range(2):
            dx = torch.zeros_like(x)
            compiled = reverse[(2, 2, 5)](
                Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), n, x.stride(0), x.stride(1),
            )
            assert "tt.atomic_rmw" not in compiled.asm["ttir"]
            assert torch.equal(dx, 2 * incoming) and torch.equal(seed, incoming)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("overlap", [False, True])
def test_borrow_seed_for_saved_columns(overlap, fresh_triton_cache):
    @triton.jit
    def columns(x, y, OVERLAP: tl.constexpr):
        i = tl.program_id(0) * 32 + tl.arange(0, 32)
        v = tl.load(x + i)
        base = y + 3 * i
        tl.store(base, 0.)
        tl.store(base + 1, 2 * v)
        tl.store(base + (1 if OVERLAP else 2), -v)

    x = torch.arange(64, device="cuda", dtype=torch.float32)
    y = torch.zeros(64, 3, device="cuda")
    seed = torch.arange(192, device="cuda", dtype=x.dtype).reshape_as(y)
    columns[(2,)](x, y, overlap)
    saved, incoming = y.clone(), seed.clone()
    expected = -incoming[:, 1] if overlap else 2 * incoming[:, 1] - incoming[:, 2]
    reverse = autodiff(columns, zeroed_grad_args="x", saved_output_args="y")
    for _ in range(2):
        dx = torch.zeros_like(x)
        compiled = reverse[(2,)](Duplicated(x, dx), Duplicated(y, seed), overlap)
        assert compiled.metadata.vtc_readonly_seeds == ([] if overlap else ["y"])
        torch.testing.assert_close(dx, expected)
        assert torch.equal(y, saved) and torch.equal(seed, incoming)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_reverse_borrowed_seed(fresh_triton_cache):
    @triton.jit
    def square(x, y):
        offsets = tl.arange(0, 64)
        value = tl.load(x + offsets)
        tl.store(y + offsets, value * value)

    x = torch.arange(64, device="cuda", dtype=torch.float32)
    reverse = autodiff(square)
    for seed in (torch.ones_like(x), x, torch.ones(65, device="cuda")[1:], torch.ones_like(x)[0].expand_as(x)):
        dx = torch.zeros_like(x)
        saved = seed.clone()
        compiled = reverse[(1,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed))
        assert compiled.metadata.vtc_unused_outputs == ["y"]
        assert compiled.metadata.vtc_readonly_seeds == ["y"]
        torch.testing.assert_close(seed, saved)
        torch.testing.assert_close(dx, 2 * x * saved)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_borrow_seed_overlapping_unused_primal(fresh_triton_cache, monkeypatch):
    @triton.jit
    def project(x, scale, y, SQUARE: tl.constexpr):
        i = tl.program_id(0) * 64 + tl.arange(0, 64)
        a = tl.load(x + i)
        b = tl.load(scale + i)
        tl.store(y + i, a * b * a if SQUARE else a * b)

    reverse = autodiff(project, fast_math=True, zeroed_grad_args="x")
    seed = torch.linspace(-1, 1, 128, device="cuda")
    before = seed.clone()
    copies = []
    clone = torch.Tensor.clone

    def track(t, *args, **kwargs):
        if t is seed:
            copies.append(t)
        return clone(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", track)
    # A second view can share the same allocation. Recheck all overlaps
    # each launch, even when the derivative is cached.
    for square, shared in [(False, False), (True, False), (False, True), (False, False)]:
        scale = seed.view_as(seed) if shared else seed + 1
        dx = torch.zeros_like(seed)
        copies.clear()
        reverse[(2,)](Duplicated(seed, dx), Const(scale), DuplicatedNoNeed.from_seed(seed), square)
        assert len(copies) == int(square or shared)
        assert torch.equal(seed, before)
        torch.testing.assert_close(dx, scale * before * (2 * before if square else 1))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_reverse_borrowed_seed_early_return(fresh_triton_cache):
    @triton.jit
    def copy_rows(x, keep, y):
        row = tl.program_id(0)
        if tl.load(keep + row) == 0:
            return
        i = row * 32 + tl.arange(0, 32)
        tl.store(y + i, tl.load(x + i))

    x = torch.randn((3, 32), device="cuda")
    keep = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int32)
    seed = torch.randn_like(x)
    dy = seed.clone()
    reverse = autodiff(copy_rows, fast_math=True, zeroed_grad_args=("x",))
    for _ in range(2):
        dx = torch.zeros_like(x)
        compiled = reverse[(3,)](Duplicated(x, dx), Const(keep), DuplicatedNoNeed.from_seed(dy))
        assert compiled.metadata.vtc_readonly_seeds == ["y"]
        assert torch.equal(dy, seed)
        torch.testing.assert_close(dx, seed * keep[:, None])


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_zeroed_grad_args(fresh_triton_cache):
    @triton.jit
    def add_bias(x, BLOCK: tl.constexpr, bias, out):
        j = tl.arange(0, BLOCK)
        i = tl.program_id(0) * BLOCK + j
        x_i = tl.load(x + i, i < 59, 0.)
        tl.store(out + i, x_i + tl.load(bias + j), i < 59)

    x = torch.randn(64, device="cuda")
    bias = torch.randn(32, device="cuda")
    seed = torch.ones_like(x)
    reverse = autodiff(add_bias)
    fresh = autodiff(add_bias, zeroed_grad_args=("x", "bias"))
    bias_only = autodiff(add_bias, zeroed_grad_args="bias")
    dx, db = torch.empty_like(x), torch.empty_like(bias)
    for diff, initial in ((reverse, 3.), (fresh, 0.), (bias_only, 5.), (reverse, 7.)):
        bias_initial = initial if diff is reverse else 0.
        dx.fill_(initial)
        db.fill_(bias_initial)
        grid = Mock(return_value=(2,))
        compiled = diff[grid if diff is fresh else (2,)](
            x=Duplicated(x, dx), BLOCK=32, bias=Duplicated(bias, db), out=DuplicatedNoNeed.from_seed(seed))
        if diff is fresh:
            grid.assert_called_once()
        ir = compiled.asm["ttir"]
        # Only x has one writer. Both programs still add into bias.
        assert ir.count("tt.atomic_rmw") == 1
        assert ir.count("tt.load") == (1 if diff is fresh else 2)
        expected = torch.ones_like(x)
        expected[59:] = 0
        torch.testing.assert_close(dx, expected + initial)
        torch.testing.assert_close(db, expected.view(2, 32).sum(0) + bias_initial)
        torch.testing.assert_close(seed, torch.ones_like(seed))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_broadcast_weight_gradient(fresh_triton_cache):
    @triton.jit
    def scale(x, w, y, rows, D: tl.constexpr):
        i = tl.program_id(0) * 32 + tl.arange(0, 32)
        j = tl.arange(0, 64)
        offset = i[:, None] * D + j[None, :]
        mask = (i[:, None] < rows) & (j[None, :] < D)
        v = tl.load(x + offset, mask, other=0.)
        # The normalization pullbacks share each feature's weight across rows.
        p = tl.broadcast_to(w + j[None, :], (32, 64))
        weight = tl.load(p, j[None, :] < D, other=0.)
        tl.store(y + offset, v * weight, mask)

    torch.manual_seed(42)
    x = torch.randn((65, 50), device="cuda")
    w = torch.randn(50, device="cuda")
    dw = torch.randn_like(w)
    seed = torch.randn_like(x)
    expected = dw + (x * seed).sum(0)
    compiled = autodiff(scale)[(3,)](Const(x), Duplicated(w, dw), DuplicatedNoNeed.from_seed(seed), *x.shape)
    updates = [line for line in compiled.asm["ttir"].splitlines() if "tt.atomic_rmw" in line]
    assert len(updates) == 1 and "tensor<1x64x!tt.ptr<f32>>" in updates[0]
    torch.testing.assert_close(dw, expected)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("folded", [False, True])
def test_reverse_triangular_reduction(fresh_triton_cache, folded):
    @triton.jit
    def prefix(x, y, FOLDED: tl.constexpr):
        p = tl.program_id(0)
        lane = tl.arange(0, 16)
        acc = tl.full((16,), 0., tl.float32)
        end = p if FOLDED else p + 1
        for j in range(0, end):
            acc += tl.load(x + j * 16 + lane)
        if FOLDED:
            acc += tl.load(x + p * 16 + lane)
        tl.store(y + p * 16 + lane, acc)

    x = torch.rand(128, device="cuda", dtype=torch.float16)
    dy = torch.arange(128, device="cuda", dtype=torch.float32)
    expected = 1 + dy.view(8, 16).flip(0).cumsum(0).flip(0)
    reverse = autodiff(prefix)
    for borrow in (True, False):
        dx = torch.ones_like(x)
        seed = dy.clone()
        output = DuplicatedNoNeed.from_seed(seed) if borrow else Duplicated(torch.empty_like(seed), seed)
        compiled = reverse[(8,)](Duplicated(x, dx), output, FOLDED=folded)
        # A consumed seed cannot be read again by another program.
        assert ("tt.atomic_rmw" in compiled.asm["ttir"]) == (not borrow)
        assert ("tt.get_num_programs" in compiled.asm["ttir"]) == borrow
        torch.testing.assert_close(dx, expected.flatten().half())
        torch.testing.assert_close(seed, dy if borrow else torch.zeros_like(seed))


@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_duplicated_no_need_detects_readback(fresh_triton_cache):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def update(out, x):
        tl.store(out, tl.load(out) * tl.load(x))

    names = ("out", "x")
    source = ASTSource(update, signature=dict.fromkeys(names, "*fp32"))
    spec = _DiffSpec("ReverseModeCombined", names, ("enzyme_dupnoneed", "enzyme_dup"),
                     names, _enzyme_version(), None, False)
    with _autodiff_pipeline(spec):
        for _ in range(2):  # The proof must survive a disk cache hit.
            compiled = triton.compile(source, target=GPUTarget("cuda", 80, 32))
            assert compiled.metadata.vtc_unused_outputs == []


@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_dead_shadows_specialize_and_cache_per_output(fresh_triton_cache):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def two_outputs(x, BLOCK: tl.constexpr, y, n, z):
        i = tl.arange(0, BLOCK)
        v = tl.load(x + i)
        tl.store(y + i, v * v, i < n)
        tl.store(z + i, v)
        tl.store(z + i, v * v, i < n)

    signature = {"x": "*fp32", "y": "*fp32", "n": "i32", "z": "*fp32"}
    source = ASTSource(two_outputs, signature=signature, constexprs={"BLOCK": 64})
    activities = ("enzyme_dup", "enzyme_const", "enzyme_dupnoneed", "enzyme_const", "enzyme_dupnoneed")
    ordinary = _DiffSpec("ReverseModeCombined", tuple(two_outputs.arg_names), activities, tuple(signature),
                         _enzyme_version(), None, False)
    # BLOCK drops out of the primal signature. In the derivative, the
    # interleaved shadows for y and z are arguments 3 and 6.
    inferred = replace(ordinary, dead_shadow_args=(1, 3))
    assert _pipeline_cache_key(ordinary) != _pipeline_cache_key(inferred)
    for spec in (ordinary, inferred, ordinary, inferred):
        with _autodiff_pipeline(spec):
            compiled = triton.compile(source, target=GPUTarget("cuda", 80, 32))
        assert compiled.metadata.vtc_unused_outputs == ["y", "z"]
        assert compiled.metadata.vtc_readonly_seeds == (["y"] if spec is inferred else [])
        # The two writes to z must both consume their adjoints.
        assert compiled.asm["ttir"].count("tt.store ") == (2 if spec is inferred else 3)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("static", [True, False])
def test_reverse_auto_replay_specializes_on_aliases(static, fresh_triton_cache):
    @triton.jit
    def sum_squares(x, out, count, STATIC: tl.constexpr):
        offsets = tl.arange(0, 64)
        total = tl.full((64,), 0.0, tl.float32)
        if STATIC:
            steps = 4
        else:
            steps = tl.minimum(count, 4)
        for i in range(steps):
            tile = tl.load(x + i * 64 + offsets)
            total += tile * tile
        tl.store(out + offsets, total)

    def run(diff, inplace=False):
        x = torch.linspace(-1.0, 1.0, 4 * 64, device="cuda").reshape(4, 64)
        dx = torch.zeros_like(x)
        out = x[1] if inplace else torch.empty_like(x[0])
        dout = dx[1] if inplace else torch.empty_like(x[0])
        dout.fill_(1)
        n = 4 if static else 3
        expected = x[:n].square().sum(0)
        grad = 2 * x
        grad[n:] = 0
        compiled = diff[(1,)](Duplicated(x, dx), Duplicated(out, dout), Const(n), STATIC=static)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(dx, grad)
        return compiled

    diff = autodiff(sum_squares)
    replay = run(diff)
    # The store overwrites a saved tile. A stale specialization would reload
    # the result of the reduction in place of that tile during reverse AD.
    taped = run(diff, inplace=True)
    assert run(diff) is replay
    assert replay.metadata.global_scratch_size == 0
    assert taped.metadata.global_scratch_size == 4 * 64 * 4
    control = vtc._autodiff._enzyme_pipeline("ReverseModeCombined")
    assert run(autodiff(sum_squares, pass_pipeline=control)).metadata.global_scratch_size == 4 * 64 * 4


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reverse_mixed_dot_reduction(dtype, fresh_triton_cache):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or later")

    @triton.jit
    def dot_loop(q, k, out):
        lane = tl.arange(0, 32)
        offset = lane[:, None] * 32 + lane[None, :]
        query = tl.load(q + offset)
        acc = tl.full((32, 32), 0.0, tl.float32)
        for i in range(4):
            key = tl.load(k + i * 1024 + offset)
            acc = tl.dot(query, tl.trans(key), acc, allow_tf32=False)
        tl.store(out + offset, acc)

    q = torch.randn((32, 32), device="cuda", dtype=dtype)
    k = torch.randn((4, 32, 32), device="cuda", dtype=dtype)
    out = torch.empty_like(q, dtype=torch.float32)
    seed = torch.randn_like(out)
    dq = torch.zeros_like(q)
    compiled = autodiff(dot_loop)[(1,)](Duplicated(q, dq), Const(k), Duplicated(out, seed.clone()))
    ttir = compiled.asm["ttir"]
    low = "bf16" if dtype == torch.bfloat16 else "f16"
    assert ttir.count(f"tensor<32x32x{low}> * tensor<32x32x{low}> -> tensor<32x32xf32>") == 2
    assert all(f"x{low}>" not in line for line in ttir.splitlines() if "scf.for" in line)
    expected = seed.to(dtype).double() @ k.double().sum(0)
    torch.testing.assert_close(dq, expected.to(dtype), atol=0.002, rtol=0.01)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_discard_terminal_atomic_sum(fresh_triton_cache):
    @triton.jit
    def partial(a, b, out, ORDER: tl.constexpr):
        row = tl.arange(0, 32)
        tile = row[:, None] * 32 + row[None, :]
        base = tl.program_id(0) * 1024
        u = tl.load(a + base + tile)
        v = tl.load(b + base + tile)
        product = tl.dot(u, v, input_precision="ieee")
        tl.atomic_add(out + tile, product, mask=row[:, None] >= row[None, :], sem=ORDER)

    torch.manual_seed(42)
    a = torch.randn((4, 32, 32), device="cuda")
    b = torch.randn_like(a)
    db = torch.zeros_like(b)
    reverse = autodiff(partial)
    for step in range(2):
        seed = torch.randn_like(a[0]) if step == 0 else torch.zeros_like(a[0])
        before = seed.clone()
        db.zero_()
        args = Const(a), Duplicated(b, db), DuplicatedNoNeed.from_seed(seed)
        kernel = reverse[(4,)](*args, ORDER="relaxed")
        assert kernel.metadata.vtc_unused_outputs == ["out"]
        assert kernel.asm["ttir"].count("tt.dot ") == 1
        assert "tt.atomic_rmw" not in kernel.asm["ttir"]
        expected = a.double().transpose(1, 2) @ before.tril().double()
        torch.testing.assert_close(db, expected.float(), atol=5e-6, rtol=1e-5)
        assert torch.equal(seed, before)

    # A release or acquire operation can order accesses to other data.
    with pytest.raises(RuntimeError, match="still used"):
        reverse[(4,)](*args, ORDER="acq_rel")


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_atomic_dot_reduction(fresh_triton_cache):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is required")

    @triton.jit
    def dot_tiles(q, k, out):
        p = tl.program_id(0)
        lane = tl.arange(0, 32)
        offsets = lane[:, None] * 32 + lane[None, :]
        acc = tl.full((32, 32), 0., tl.float32)
        for i in range(2):
            query = tl.load(q + i * 1024 + offsets).to(tl.bfloat16)
            key = tl.load(k + (p * 2 + i) * 1024 + offsets).to(tl.bfloat16)
            acc = tl.dot(query, tl.trans(key), acc)
        tl.store(out + p * 1024 + offsets, acc)

    # Two value tiles contribute to the same prefilled FP32 dQ.
    torch.manual_seed(42)
    q = torch.randn((2, 32, 32), device="cuda")
    k = torch.randn((2, 2, 32, 32), device="cuda")
    seed = torch.randn((2, 32, 32), device="cuda", dtype=torch.bfloat16)
    before = seed.clone()
    dq = torch.randn_like(q)
    expected = dq.double() + (seed[:, None].double() @ k.bfloat16().double()).sum(0)
    compiled = autodiff(dot_tiles)[(2,)](Duplicated(q, dq), Const(k), DuplicatedNoNeed.from_seed(seed))
    ttir = compiled.asm["ttir"]
    assert "ttg.global_scratch_alloc" not in ttir
    assert "tt.atomic_rmw fadd" in ttir
    assert "tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>" in ttir
    assert "tensor<32x32xf32> * tensor<32x32xf32>" not in ttir
    torch.testing.assert_close(dq, expected.float())
    assert torch.equal(before, seed)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fast_math", [False, True])
def test_gated_dot_loop(dtype, fast_math, fresh_triton_cache):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or later")

    @triton.jit
    def gated(x, v, gate, out):
        i = tl.arange(0, 32)
        tile = i[:, None] * 32 + i[None, :]
        w = tl.load(v + tile)
        for t in range(3):
            offset = t * 1024 + tile
            q = tl.load(x + offset) * 0.5
            g = tl.load(gate + offset)
            y = tl.dot(q.to(w.dtype), w, input_precision="ieee")
            tl.store(out + offset, y * g)

    torch.manual_seed(42)
    x = torch.randn((3, 32, 32), device="cuda")
    gate = torch.randn_like(x)
    # One nonzero per row isolates rounding of the gated seed from
    # differences in FP32 summation order between CUDA and tensor cores.
    v = torch.eye(32, device="cuda", dtype=dtype).roll(1, 1) * 1.5
    dx = torch.zeros_like(x)
    seed = torch.randn_like(x)
    before = seed.clone()
    compiled = autodiff(gated, fast_math=fast_math)[(1,)](
        Duplicated(x, dx), Const(v), Const(gate), DuplicatedNoNeed.from_seed(seed)
    )
    ttir = compiled.asm["ttir"]
    low = "bf16" if dtype == torch.bfloat16 else "f16"
    assert ttir.count(f"tensor<32x32x{low}> * tensor<32x32x{low}> -> tensor<32x32xf32>") == int(fast_math)
    assert ttir.count("tensor<32x32xf32> * tensor<32x32xf32>") == 1 - fast_math
    adjoint = before * gate
    if fast_math:
        adjoint = adjoint.to(dtype)
    expected = (adjoint.double() @ v.double().T).to(dtype).float() * 0.5
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)
    assert torch.equal(seed, before)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_paired_dot_seed(dtype, fast_math, masked, fresh_triton_cache):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or later")

    @triton.jit
    def scaled_dot(a, b, scale, out, MASK: tl.constexpr):
        i = tl.arange(0, 32)
        tile = i[:, None] * 32 + i[None, :]
        x = tl.load(a + tile)
        y = tl.load(b + tile)
        s = tl.load(scale + i)
        scaled = y * s[:, None]
        if MASK:
            scaled = tl.where(i[:, None] >= i[None, :], scaled * s[None, :], 0.0)
        tl.store(out + tile, tl.dot(x, scaled.to(x.dtype), input_precision="ieee"))

    torch.manual_seed(46)
    a = torch.randn((32, 32), device="cuda", dtype=dtype)
    b = torch.randn(a.shape, device="cuda")
    scale = torch.randn(32, device="cuda")
    seed = torch.randn_like(b)
    before = seed.clone()
    da = torch.zeros_like(b)
    db = torch.zeros_like(b)
    ds = torch.zeros_like(scale)
    compiled = autodiff(scaled_dot, fast_math=fast_math)[(1,)](
        Duplicated(a, da), Duplicated(b, db), Duplicated(scale, ds), DuplicatedNoNeed.from_seed(seed), MASK=masked
    )
    ttir = compiled.asm["ttir"]
    low = "bf16" if dtype == torch.bfloat16 else "f16"
    assert ttir.count(f"tensor<32x32x{low}> * tensor<32x32x{low}> -> tensor<32x32xf32>") == 1 + fast_math
    assert ttir.count("tensor<32x32xf32> * tensor<32x32xf32>") == 1 - fast_math
    rounded = seed.to(dtype).double()
    product = a.double().T @ rounded if fast_math else (a.float().T @ seed).to(dtype).double()
    scaled = b * scale[:, None]
    extra = 0
    if masked:
        product = product.tril()
        extra = (product * scaled).sum(0)
        product = product * scale[None, :]
        scaled = (scaled * scale[None, :]).tril()
    scaled = scaled.to(dtype).double()
    torch.testing.assert_close(da, (rounded @ scaled.T).float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(db, (product * scale[:, None]).float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ds, ((product * b).sum(1) + extra).float(), atol=5e-5, rtol=1e-5)
    assert torch.equal(seed, before)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_tiled_fp32_dot(fresh_triton_cache):
    @triton.jit(do_not_specialize=["width"])
    def projection(x, w, bias, out, width):
        row = tl.arange(0, 64)
        k = tl.arange(0, 64)
        ij = row[:, None] * 64 + k[None, :]
        active = k[None, :] < width
        a = tl.load(x + ij, active, 0.)
        b = tl.load(w + ij, active, 0.)
        c = tl.load(bias + ij)
        y = tl.dot(a, tl.trans(b), c, input_precision="ieee")
        tl.store(out + ij, y * y)

    # Binary fractions keep every product and partial sum representable
    # in FP32. Padding contains NaNs to expose a lost predicate.
    gen = torch.Generator().manual_seed(107)

    def sample():
        return torch.randint(-8, 9, (64, 64), generator=gen).float() / 8

    reverse = autodiff(projection, fast_math=True)
    previous = None
    grad = torch.full((64, 64), 3., device="cuda")
    expected = grad.cpu().double()
    for width in (41, 53):
        x, w, c, seed = (sample() for _ in range(4))
        x[:, width:] = w[:, width:] = float("nan")
        bias = c.double().requires_grad_()
        loss = (x[:, :width].double() @ w[:, :width].double().T + bias).square()
        expected += torch.autograd.grad(loss, bias, seed.double())[0]
        dy = seed.cuda()
        kernel = reverse[(1,)](Const(x.cuda()), Const(w.cuda()), Duplicated(c.cuda(), grad),
                               DuplicatedNoNeed.from_seed(dy), width, num_warps=4, num_stages=1)
        assert previous is None or kernel is previous
        previous = kernel
        ttir = kernel.asm["ttir"]
        assert "scf.for" in ttir and "tensor<64x16xf32> * tensor<16x64xf32>" in ttir
        torch.testing.assert_close(grad.cpu(), expected.float(), rtol=0, atol=0)
        assert torch.equal(dy.cpu(), seed)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_centered_exponential_tape(dtype, fresh_triton_cache):
    @triton.jit
    def paths(x, w, length, out):
        col = tl.arange(0, 32)
        n = tl.minimum(tl.load(length), 16)
        state = tl.where(col == 0, 0., -float("inf")).to(x.dtype.element_ty)
        for i in tl.range(1, n):
            prev = tl.gather(state, (col + 31) % 32, axis=0)
            a = state + tl.load(x + i * 32 + col)
            b = tl.where(col > 0, prev + tl.load(w + i * 32 + col), -float("inf"))
            peak = tl.maximum(a, b)
            total = tl.exp(a - peak) + tl.exp(b - peak)
            empty = (a == -float("inf")) & (b == -float("inf"))
            state = tl.where(empty, -float("inf"), peak + tl.log(total))
        tl.store(out + col, tl.where(state == -float("inf"), 0., state))

    # Compare with probability-space autograd. Columns beyond the current
    # wavefront have two absent predecessors, including on paths that can
    # become reachable later. Exercise ties and both one-sided boundaries.
    gen = torch.Generator().manual_seed(37)
    x, w = (torch.randn((16, 32), generator=gen, dtype=dtype) for _ in range(2))
    x[:4].zero_()
    w[:4].zero_()
    seed = torch.randn(32, dtype=dtype, generator=gen)
    reverse = autodiff(paths, fast_math=True, strong_zero=True)
    dx = torch.full_like(x, 1.125, device="cuda")
    dw = torch.full_like(w, -0.75, device="cuda")
    expected_x, expected_w = dx.cpu().double(), dw.cpu().double()
    for n in (7, 1, 16):
        u, v = x.to(torch.float64, copy=True), w.to(torch.float64, copy=True)
        u.requires_grad_()
        v.requires_grad_()
        p = torch.zeros(32, dtype=torch.float64)
        p[0] = 1.
        for i in range(1, n):
            p = p * u[i].exp() + torch.cat((p.new_zeros(1), p[:-1])) * v[i].exp()
        ref = torch.where(p > 0., p, 1.).log()
        if n > 1:
            gx, gw = torch.autograd.grad(ref, (u, v), seed.double())
            expected_x += gx
            expected_w += gw
        a, b, dy = x.cuda(), w.cuda(), seed.cuda()
        length = torch.tensor([n], device="cuda", dtype=torch.int32)
        result = torch.empty_like(dy)
        paths[(1,)](a, b, length, result, num_warps=1)
        kernel = reverse[(1,)](Duplicated(a, dx), Duplicated(b, dw), Const(length),
                               DuplicatedNoNeed.from_seed(dy), num_warps=1)
        torch.testing.assert_close(result.cpu(), ref.to(dtype))
        torch.testing.assert_close(dx.cpu(), expected_x.to(dtype))
        torch.testing.assert_close(dw.cpu(), expected_w.to(dtype))
        assert torch.equal(a.cpu(), x) and torch.equal(b.cpu(), w) and torch.equal(dy.cpu(), seed)
        assert kernel.asm["ttir"].count("math.exp ") == 2
        assert kernel.asm["ttir"].count("ttg.global_scratch_alloc") == 2


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_borrow_seed_across_early_return(dtype, fresh_triton_cache):
    @triton.jit
    def rows(x, valid, y):
        row = tl.program_id(0)
        if tl.load(valid + row) == 0:
            tl.store(y + row, 0.)
            return
        value = tl.load(x + row)
        tl.store(y + row, value * value)

    # The constant-output branch can discard the seed. Its address is
    # identical to the address read by the other branch of this program.
    x = torch.arange(7, device="cuda", dtype=dtype) - 2
    valid = torch.tensor([1, 1, 0, 1, 0, 0, 1], device="cuda", dtype=torch.int32)
    dy = 2 * x + 1
    incoming = dy.clone()
    reverse = autodiff(rows, fast_math=True, zeroed_grad_args="x")
    for _ in range(2):
        dx = torch.zeros_like(x)
        kernel = reverse[(7,)](Duplicated(x, dx), Const(valid), DuplicatedNoNeed.from_seed(dy))
        torch.testing.assert_close(dx, 2 * x * valid * incoming, atol=0, rtol=0)
        assert kernel.metadata.vtc_readonly_seeds == ["y"]
        assert torch.equal(dy, incoming)
        valid.logical_not_()


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("partial", [False, True])
def test_probability_difference_projection(partial, fresh_triton_cache):
    @triton.jit(do_not_specialize=["n"])
    def contrast(x, y, out, n, PARTIAL: tl.constexpr):
        row = tl.program_id(0)
        c = tl.arange(0, 64)
        i = row * 64 + c
        visible = c < n
        a = tl.load(x + i, visible, -float("inf"))
        b = tl.load(y + i, visible, -float("inf"))
        u = a - tl.max(a, 0)
        v = b - tl.max(b, 0)
        p = u - tl.log(tl.sum(tl.exp(u), 0))
        q = v - tl.log(tl.sum(tl.exp(v), 0))
        w = vtc.stop_gradient(tl.exp(p) - tl.exp(q))
        use = (c < 9) if PARTIAL else visible
        tl.store(out + row, tl.sum(tl.where(use, w * (p - q), 0.), 0))

    # The normalization corrections are nonzero when the objective
    # uses just a prefix of the probability row. Include ties, a large
    # constant offset and a non-power-of-two masked tail.
    gen = torch.Generator().manual_seed(115)
    n = 51
    x, y = (torch.randn((4, 64), generator=gen) for _ in range(2))
    x[0, :2] = y[0, 4:6] = 12.
    x[1] += 1.e7
    y[1] -= 1.e7
    x[:, n:] = y[:, n:] = float("nan")
    seed = torch.tensor([1.5, -0.75, 0., -2.])
    a, b = (t[:, :n].double().requires_grad_() for t in (x, y))
    u, v = a.log_softmax(1), b.log_softmax(1)
    w = (u.exp() - v.exp()).detach()
    ref = (w * (u - v))[:, :9 if partial else n].sum(1)
    gx, gy = torch.autograd.grad(ref, (a, b), seed.double())
    dx, dy = (torch.full_like(x, t, device="cuda") for t in (1., -2.))
    upstream = seed.cuda()
    reverse = autodiff(contrast, fast_math=True)
    kernel = reverse[(4,)](Duplicated(x.cuda(), dx), Duplicated(y.cuda(), dy),
                           DuplicatedNoNeed.from_seed(upstream), n, partial)
    expected_x, expected_y = torch.ones_like(x), torch.full_like(y, -2.)
    expected_x[:, :n] += gx.float()
    expected_y[:, :n] += gy.float()
    torch.testing.assert_close(dx.cpu(), expected_x, rtol=3e-6, atol=2e-6)
    torch.testing.assert_close(dy.cpu(), expected_y, rtol=3e-6, atol=2e-6)
    assert torch.equal(upstream.cpu(), seed)
    assert kernel.asm["ttir"].count('"tt.reduce"') == (6 if partial else 4)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("fresh", [False, True])
def test_reverse_batch_stride(fresh, fresh_triton_cache):
    @triton.jit(do_not_specialize=["batch_stride"])
    def copy_batch(x, out, batch_stride, rows):
        i = tl.program_id(0)
        j = tl.program_id(1)
        cols = tl.arange(0, 32)
        value = tl.load(x + i * batch_stride + j * 32 + cols)
        tl.store(out + (i * rows + j) * 32 + cols, value)

    x = torch.randn((2, 5, 32), device="cuda", dtype=torch.float16)
    seed = torch.randint(-7, 8, x.shape, device="cuda").to(x.dtype)
    diff = autodiff(copy_batch, zeroed_grad_args=("x",) if fresh else ())
    # Same shapes, launch grid and scalar divisibility. At a
    # shorter stride two programs write the last row of the first batch.
    for stride in (160, 128, 160):
        dx = torch.full_like(x, 0 if fresh else 3)
        expected = dx.clone()
        for i in range(2):
            expected.flatten()[i * stride:i * stride + 160].add_(seed[i].flatten())
        kernel = diff[(2, 5)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), stride, 5)
        assert ("tt.atomic_rmw" in kernel.asm["ttir"]) == (stride == 128)
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("fresh", [False, True])
def test_reverse_grid_stride_bounds(fresh, fresh_triton_cache):
    @triton.jit(do_not_specialize=["t", "u", "n"])
    def copy_rows(x, out, t, u, n):
        i = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1).to(tl.int64)
        k = tl.program_id(2).to(tl.int64)
        col = tl.arange(0, 32)
        src = ((i * t + j) * u + k) * n + col
        dst = ((i * 12 + j) * 8 + k) * n + col
        value = tl.load(x + src, col < n, 0.)
        tl.store(out + dst, value, col < n)

    x = torch.randn((3, 11, 7, 29), device="cuda", dtype=torch.float16)
    seed = torch.randint(-7, 8, (2, 12, 8, 29), device="cuda").to(x.dtype)
    diff = autodiff(copy_rows, zeroed_grad_args=("x",) if fresh else ())
    # All launches fit one power-of-two bucket. The last row or column of
    # an oversized grid aliases the first one of its neighbor in x only.
    for y, z in ((11, 7), (12, 7), (11, 8), (10, 6)):
        dx = torch.full_like(x, 0 if fresh else 3)
        expected = dx.clone()
        rows = torch.arange(2, device="cuda")[:, None, None] * 11 + torch.arange(y, device="cuda")[:, None]
        indices = rows * 7 + torch.arange(z, device="cuda")
        expected.flatten(0, 2).index_add_(0, indices.flatten(), seed[:, :y, :z].flatten(0, 2))
        kernel = diff[(2, y, z)](Duplicated(x, dx), Duplicated(torch.empty_like(seed), seed.clone()), 11, 7, 29)
        assert ("tt.atomic_rmw" in kernel.asm["ttir"]) == (y > 11 or z > 7)
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reverse_disjoint_loop_updates(dtype, fresh_triton_cache):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is required")

    @triton.jit
    def copy_tiles(x, out, GAP: tl.constexpr):
        base = tl.program_id(0) * 64 + tl.arange(0, 16)
        for i in range(2):
            index = base + i * 16
            a = tl.load(x + index)
            b = tl.load(x + index + GAP)
            tl.store(out + index, a)
            tl.store(out + index + 32, b)

    x = torch.randn((3, 64), device="cuda", dtype=dtype)
    out = torch.empty_like(x)
    seed = torch.ones_like(x)
    dx = torch.full_like(x, 7)
    # The second site at iteration zero collides with the first at iteration one.
    colliding = autodiff(copy_tiles)[(3,)](Duplicated(x, dx), Duplicated(out, seed.clone()), GAP=16)
    assert colliding.asm["ttir"].count("tt.atomic_rmw") == 2
    assert (dx.view(3, 4, 16) == dx.new_tensor([8, 9, 8, 7])[None, :, None]).all()

    # Compare against atomic accumulation into the same prefilled gradient.
    tiny = torch.finfo(dtype).tiny
    seed.normal_()
    seed[0, :6] = seed.new_tensor([0., -0., tiny, -tiny, tiny / 2, -tiny / 2])
    dx.normal_()
    dx[0, :6] = -seed[0, :6]
    expected = dx.clone()
    pipeline = vtc._autodiff._enzyme_pipeline("ReverseModeCombined")
    control = autodiff(copy_tiles, pass_pipeline=pipeline)
    atomic = control[(3,)](Duplicated(x, expected), Duplicated(out, seed.clone()), GAP=32)
    assert atomic.asm["ttir"].count("tt.atomic_rmw") == 2
    unique = autodiff(copy_tiles)[(3,)](Duplicated(x, dx), Duplicated(out, seed.clone()), GAP=32)
    assert "tt.atomic_rmw" not in unique.asm["ttir"]
    assert torch.equal(dx.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_reverse_loop_unbounded(fresh_triton_cache):
    @triton.jit
    def sine(x, out, n):
        idx = tl.arange(0, 64)
        y = tl.load(x + idx)
        for _ in range(n):
            y = tl.sin(y)
        tl.store(out + idx, y)

    x, dx, out, seed = (torch.empty(64, device="cuda") for _ in range(4))
    with pytest.raises(RuntimeError, match="cannot prove a constant upper bound for Triton tape length"):
        autodiff(sine).warmup(Duplicated(x, dx), Duplicated(out, seed), Const(7), grid=(1,))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("static", [True, False])
def test_reverse_loop_tape(static, fresh_triton_cache):
    from triton.runtime import _allocation

    @triton.jit
    def sine(x, out, counts, STATIC: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * 64 + tl.arange(0, 64)
        y = tl.load(x + idx)
        if STATIC:
            steps = 4
        else:
            steps = tl.minimum(tl.load(counts + pid), 4)
        for _ in range(steps):
            y = tl.sin(3.141592653589793 * y)
        tl.store(out + idx, y)

    counts = torch.tensor([0, 1, 2, 4, 5], dtype=torch.int32, device="cuda")
    grid = (counts.numel(),)
    x = torch.linspace(-0.25, 0.25, 64 * grid[0], device="cuda").reshape(-1, 64)
    seed = torch.linspace(0.1, 0.9, x.numel(), device=x.device).reshape_as(x)
    inp = x.detach().requires_grad_()
    ref = inp
    for i in range(4):
        y = torch.sin(torch.pi * ref)
        ref = y if static else torch.where(counts[:, None] > i, y, ref)
    grad = torch.autograd.grad(ref, inp, seed)[0]

    diff = autodiff(sine)
    dx, out, dout = torch.ones_like(x), torch.empty_like(x), seed.clone()
    args = Duplicated(x, dx), Duplicated(out, dout), Const(counts)
    kernel = diff.warmup(*args, grid=grid, STATIC=static)
    assert "ttg.global_scratch_alloc" in kernel.asm["ttir"]
    assert "memref." not in kernel.asm["ttir"]
    assert kernel.metadata.global_scratch_size == 4 * 64 * 4

    requests = []

    def allocate(size, alignment, stream):
        requests.append(size)
        return torch.empty(size, dtype=torch.uint8, device=x.device)

    token = _allocation._allocator.set(_allocation.NullAllocator())
    try:
        for launch in (1, 2):
            if launch == 2:
                triton.set_allocator(allocate)
            previous = _allocation._allocator.get()
            dout.copy_(seed)
            diff[grid](*args, STATIC=static)
            assert _allocation._allocator.get() is previous
            torch.testing.assert_close(out, ref)
            torch.testing.assert_close(dx, 1 + launch * grad, atol=3e-4, rtol=1e-4)
            torch.testing.assert_close(dout, torch.zeros_like(dout))
        assert requests == [grid[0] * kernel.metadata.global_scratch_size]
    finally:
        _allocation._allocator.reset(token)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_reverse_nested_loop_tape(fresh_triton_cache):
    @triton.jit
    def nested(x, out, counts):
        pid = tl.program_id(0)
        idx = pid * 64 + tl.arange(0, 64)
        y = tl.load(x + idx)
        rows = tl.minimum(tl.load(counts + 2 * pid), 4)
        cols = tl.minimum(tl.load(counts + 2 * pid + 1), 3)
        for i in range(rows):
            for j in range(cols):
                y = tl.sin(1.03 * y + (i + j) * 0.01)
        tl.store(out + idx, y)

    counts = torch.tensor([[0, 3], [4, 0], [2, 1], [3, 2], [4, 3], [5, 6]], dtype=torch.int32, device="cuda")
    grid = (len(counts),)
    x = torch.linspace(-3, 3, 64 * grid[0], device="cuda").reshape(-1, 64)
    seed = torch.linspace(0.5, 1.25, x.numel(), device=x.device).reshape_as(x)
    inp = x.double().requires_grad_()
    ref = inp
    for i in range(4):
        for j in range(3):
            active = (counts[:, :1] > i) & (counts[:, 1:] > j)
            ref = torch.where(active, torch.sin(1.03 * ref + (i + j) * 0.01), ref)
    grad = torch.autograd.grad(ref, inp, seed.double())[0]

    dx, out, dout = torch.zeros_like(x), torch.empty_like(x), seed.clone()
    kernel = autodiff(nested)[grid](Duplicated(x, dx), Duplicated(out, dout), Const(counts))
    assert kernel.metadata.global_scratch_size == 4 * 3 * 64 * 4
    assert "memref." not in kernel.asm["ttir"]
    torch.testing.assert_close(out.double(), ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(dx.double(), grad, atol=1e-5, rtol=5e-5)
    torch.testing.assert_close(dout, torch.zeros_like(dout))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_autodiff_hoists_shared_projection(fresh_triton_cache):
    @triton.jit
    def cell(w, x, out, decay, steps, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        weight = tl.load(w + i)
        feature = tl.load(x + i)
        state = 0.0
        for _ in range(steps):
            state = decay * state + tl.sum(weight * feature, axis=0)
        tl.store(out, state)

    device = triton.runtime.driver.active.get_active_torch_device()
    w = torch.linspace(0.25, 1, 128, device=device)
    x = torch.linspace(-0.5, 1, 128, device=device)
    decay, steps = 0.875, 13
    factor = (1 - decay**steps) / (1 - decay)
    out = torch.empty(1, device=device)
    # Use the same JIT function and launch signature for both pipelines.
    no_licm = "enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse"
    kernels = []
    for pipeline in (None, no_licm, None):
        dw = torch.zeros_like(w)
        seed = torch.full_like(out, -0.5)
        diff = autodiff(cell, pass_pipeline=pipeline)
        compiled = diff[(1,)](Duplicated(w, dw), Const(x), Duplicated(out, seed), Const(decay), Const(steps), BLOCK=128)
        torch.testing.assert_close(out, (torch.dot(w, x) * factor).reshape(1))
        torch.testing.assert_close(dw, -0.5 * factor * x)
        torch.testing.assert_close(seed, torch.zeros_like(seed))
        loops = [line for line in compiled.asm["ttir"].splitlines() if "scf.for " in line]
        assert loops
        carries_vector = any("tensor<128xf32>" in line for line in loops)
        assert carries_vector == (pipeline == no_licm)
        kernels.append(compiled)
    assert kernels[0] is kernels[2]
    assert kernels[0].hash != kernels[1].hash


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("pipeline", [None, "enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize"])
def test_reverse_masked_sqrt_strong_zero(pipeline, fresh_triton_cache):
    device = triton.runtime.driver.active.get_active_torch_device()

    @triton.jit
    def masked_sqrt(x, out):
        i = tl.arange(0, 64)
        value = tl.load(x + i)
        tl.store(out + i, tl.where(value > 0, tl.sqrt(value), 0.0))

    x = torch.tensor([-1., 0., 1., 4.], device=device).repeat(16)
    dx = torch.zeros_like(x)
    out = torch.empty_like(x)
    seed = torch.ones_like(x)
    diff = autodiff(masked_sqrt, strong_zero=True, pass_pipeline=pipeline)
    diff[(1,)](Duplicated(x, dx), Duplicated(out, seed))
    torch.testing.assert_close(out, torch.tensor([0., 0., 1., 2.], device=device).repeat(16))
    torch.testing.assert_close(dx, torch.tensor([0., 0., 0.5, 0.25], device=device).repeat(16))
    torch.testing.assert_close(seed, torch.zeros_like(seed))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_reverse_shared_polynomial_columns(dtype, fresh_triton_cache):
    @triton.jit
    def project(xp, yp, out0, out1, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(xp + offsets, mask, other=0.)
        y = tl.load(yp + offsets, mask, other=0.)
        if x.dtype == tl.float16 or x.dtype == tl.bfloat16:
            x, y = x.to(tl.float32), y.to(tl.float32)
        a = (2. * x * y - 3. * x * x) * y * x
        b = (5. * y * x + 7. * x * x) * x * y
        tl.store(out0 + offsets, a, mask)
        tl.store(out1 + offsets, b, mask)

    device = triton.runtime.driver.active.get_active_torch_device()
    x = torch.linspace(-1., 1., 259, device=device, dtype=dtype)
    y = torch.linspace(0.75, -0.25, 259, device=device, dtype=dtype)
    g, h = x.cos(), y.sin()
    saved = g.clone(), h.clone()
    grad = autodiff(project, fast_math=True, zeroed_grad_args=("xp", "yp"))
    for _ in range(2):
        dx, dy = torch.zeros_like(x), torch.zeros_like(y)
        grad[(3, )](Duplicated(x, dx), Duplicated(y, dy), DuplicatedNoNeed.from_seed(g),
                    DuplicatedNoNeed.from_seed(h), x.numel(), BLOCK=128)
        a, b, s, t = [v.double() for v in (x, y, g, h)]
        p, q = 2 * s + 5 * t, -3 * s + 7 * t
        torch.testing.assert_close(dx, (2 * p * a * b**2 + 3 * q * a**2 * b).to(dtype))
        torch.testing.assert_close(dy, (2 * p * a**2 * b + q * a**3).to(dtype))
        torch.testing.assert_close((g, h), saved, rtol=0, atol=0)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("constant_y", [False, True])
def test_reverse_autodiff_product(constant_y, fresh_triton_cache):
    device = triton.runtime.driver.active.get_active_torch_device()

    @triton.jit
    def product(x, y, output, stride, n_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        a = tl.load(x + offsets * stride, mask, other=0)
        b = tl.load(y + offsets * stride, mask, other=0)
        tl.store(output + offsets, a * b, mask)

    n_elements = 259
    x = torch.rand(384, device=device)
    y = torch.rand_like(x)
    dx = torch.full_like(x, 2.0)
    dy = torch.full_like(y, 3.0)
    output = torch.full_like(x, -1.0)
    seed = torch.rand_like(x)
    doutput = seed.clone()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK"]), )
    diff = autodiff(product)
    args = (Duplicated(x, dx), Const(y) if constant_y else Duplicated(y, dy), Duplicated(output, doutput), Const(1))
    compiled = diff.warmup(*args, grid=grid, n_elements=n_elements, BLOCK=128)
    assert "revdiffeproduct" in compiled.asm["ttir"]
    for launch in range(1, 3):
        doutput.copy_(seed)
        diff[grid](*args, n_elements=n_elements, BLOCK=128)
        torch.testing.assert_close(output[:n_elements], (x * y)[:n_elements])
        torch.testing.assert_close(dx[:n_elements], (2.0 + launch * y * seed)[:n_elements])
        if constant_y:
            torch.testing.assert_close(dy, torch.full_like(dy, 3.0))
        else:
            torch.testing.assert_close(dy[:n_elements], (3.0 + launch * x * seed)[:n_elements])
        torch.testing.assert_close(doutput[:n_elements], torch.zeros_like(doutput[:n_elements]))
        torch.testing.assert_close(doutput[n_elements:], seed[n_elements:])
        torch.testing.assert_close(dx[n_elements:], torch.full_like(dx[n_elements:], 2.0))
        torch.testing.assert_close(dy[n_elements:], torch.full_like(dy[n_elements:], 3.0))
        torch.testing.assert_close(output[n_elements:], torch.full_like(output[n_elements:], -1.0))


@pytest.mark.skipif(not is_cuda(), reason="only currently tested on CUDA")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton fwddiff")
@pytest.mark.parametrize("pipeline", [None, "enzyme-wrap{...},canonicalize{max-iterations=2},cse"])
def test_fwddiff_vector_add(pipeline, fresh_triton_cache):
    device = triton.runtime.driver.active.get_active_torch_device()

    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, stride, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        strided_offsets = offsets * stride
        x = tl.load(x_ptr + strided_offsets, mask=mask)
        y = tl.load(y_ptr + strided_offsets, mask=mask)
        tl.store(output_ptr + strided_offsets, x + y, mask=mask)

    n_elements = 1024
    x = torch.rand(n_elements, device=device)
    y = torch.rand(n_elements, device=device)
    dx = torch.full_like(x, 2.0)
    dy = torch.full_like(y, 3.0)
    output = torch.empty_like(x)
    doutput = torch.empty_like(output)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )

    diff = fwddiff(add_kernel, pass_pipeline=pipeline)
    compiled = diff.warmup(
        Duplicated(x, dx),
        Duplicated(y, dy),
        Duplicated(output, doutput),
        Const(1),
        n_elements=n_elements,
        BLOCK_SIZE=1024,
        grid=grid,
    )
    assert "fwddiffeadd_kernel" in compiled.asm["ttir"]
    assert compiled.asm["ttir"].count("tt.store") == 2

    diff[grid](
        Duplicated(x, dx),
        Duplicated(y, dy),
        Duplicated(output, doutput),
        Const(1),
        n_elements=n_elements,
        BLOCK_SIZE=1024,
    )

    torch.testing.assert_close(output, x + y)
    torch.testing.assert_close(doutput, dx + dy)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("fast", [False, True])
def test_stop_gradient_per_use(fast, fresh_triton_cache):
    @triton.jit
    def scale(x, out):
        i = tl.arange(0, 64)
        a = tl.load(x + i)
        w = vtc.stop_gradient(tl.sum(a, 0))
        tl.store(out + i, a * w + vtc.stop_gradient(a))

    vjp = autodiff(scale, fast_math=fast, zeroed_grad_args=("x",))
    jvp = fwddiff(scale, fast_math=fast)
    x = torch.arange(64, device="cuda", dtype=torch.float32) / 64
    y, dy, dx = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    for step in range(2):
        x.add_(step)
        seed = x.flip(0)
        expected = x * x.sum() + x
        tangent = seed * x.sum()
        scale[(1,)](x, y)
        torch.testing.assert_close(y, expected)
        dx.zero_()
        vjp[(1,)](Duplicated(x, dx), Duplicated(y, seed.clone()))
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(dx, tangent)
        jvp[(1,)](Duplicated(x, seed), Duplicated(y, dy))
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(dy, tangent)
        # Re-enter the ordinary compilation path after the derivative traces.
        scale[(1,)](x, y, num_warps=2)
        torch.testing.assert_close(y, expected)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("vector", [False, True])
def test_saved_value_reuses_only_primal(vector, fresh_triton_cache):
    @triton.jit
    def square_sum(x, cache, out, VECTOR: tl.constexpr):
        i = tl.arange(0, 64)
        a = tl.load(x + i)
        if VECTOR:
            total = vtc.saved_value(a + a, tl.load(cache + i))
            tl.store(out + i, total * total)
        else:
            total = vtc.saved_value(tl.sum(a, 0), tl.load(cache))
            tl.store(out, total * total)

    vjp = autodiff(square_sum, zeroed_grad_args=("x",))
    jvp = fwddiff(square_sum)
    x = torch.arange(64, device="cuda", dtype=torch.float32) / 64
    for step in range(2):
        x.add_(step)
        cache = 2.0 * x if vector else x.sum().view(1)
        incoming = torch.full_like(cache, 2.0 - step)
        dx, dc = torch.zeros_like(x), torch.ones_like(cache)
        y, dy = torch.empty_like(cache), torch.empty_like(cache)
        square_sum[(1,)](x, cache, y, vector)
        torch.testing.assert_close(y, cache.square())
        binary = vjp[(1,)](Duplicated(x, dx), Duplicated(cache, dc), Duplicated(y, incoming.clone()), vector)
        torch.testing.assert_close(y, cache.square())
        torch.testing.assert_close(dx, ((4 if vector else 2) * incoming * cache).expand_as(x))
        torch.testing.assert_close(dc, torch.ones_like(dc))
        assert "tt.extern_elementwise" not in binary.asm["ttir"]
        assert "tt.reduce" not in binary.asm["ttir"]
        jvp[(1,)](Duplicated(x, torch.ones_like(x)), Duplicated(cache, dc), Duplicated(y, dy), vector)
        torch.testing.assert_close(dy, 2 * cache * (2 if vector else 64))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp32_input_accumulation(dtype, fresh_triton_cache):
    @triton.jit
    def shared(w, out, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        a = tl.load(w + col).to(tl.float32)
        tl.store(out + row * BLOCK + col, a * 1.0003)

    reverse = autodiff(shared, fast_math=True)
    w = torch.linspace(-1, 1, 64, device="cuda", dtype=dtype)
    seed = torch.arange(8 * 64, device="cuda", dtype=torch.float32).reshape(8, 64) / 512
    dw = torch.full_like(w, 0.125, dtype=torch.float32)
    expect = dw + seed.sum(0) * 1.0003
    for dy in (seed, torch.zeros_like(seed)):
        k = reverse[lambda meta: (8,)](Duplicated(w, dw), DuplicatedNoNeed.from_seed(dy), 64)
        assert k.src.signature[1] == "*fp32"
        assert "tt.ptr<f32>" in next(l for l in k.asm["ttir"].splitlines() if "tt.atomic_rmw" in l)
        torch.testing.assert_close(dw, expect, atol=1.e-6, rtol=1.e-6)
    # The narrower specialization has its own executable and launch signature.
    narrow = torch.zeros_like(w)
    k = reverse[(8,)](Duplicated(w, narrow), DuplicatedNoNeed.from_seed(seed), 64)
    assert k.src.signature[1] == k.src.signature[0]
    torch.testing.assert_close(narrow.float(), seed.sum(0) * 1.0003, atol=0.02, rtol=0.01)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_fp32_gradient_rejects_unsafe_pairs(fresh_triton_cache):
    @triton.jit
    def copy(x, y):
        i = tl.arange(0, 64)
        tl.store(y + i, tl.load(x + i))

    x = torch.ones(64, dtype=torch.float16, device="cuda")
    y, dy = x.clone(), x.clone()
    wide = x.float()
    with pytest.raises(TypeError, match="Unsupported derivative dtype"):
        fwddiff(copy)[(1,)](Duplicated(x, wide), Duplicated(y, dy))
    with pytest.raises(TypeError, match="Unsupported derivative dtype"):
        autodiff(copy)[(1,)](Duplicated(x, wide.double()), Duplicated(y, dy))
    with pytest.raises(ValueError, match="shape and element strides"):
        autodiff(copy)[(1,)](Duplicated(x, wide[:31]), Duplicated(y, dy))
    with pytest.raises(ValueError, match="aligned, disjoint"):
        autodiff(copy)[(1,)](Duplicated(x, wide), Duplicated(wide, wide.clone()))
    with pytest.raises(TypeError, match="Unsupported derivative dtype"):
        autodiff(copy)[(1,)](Duplicated(x, x.clone()), DuplicatedNoNeed(y, wide))
    with pytest.raises(RuntimeError, match="requires additive input gradients"):
        autodiff(copy)[(1,)](Duplicated(x, x.clone()), Duplicated(y, wide))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
def test_fp32_descriptor_accumulation(fresh_triton_cache):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("TMA requires Hopper or later")

    @triton.jit
    def scale(x, out):
        pid = tl.program_id(0)
        src = tl.make_tensor_descriptor(x, [16, 16], [16, 1], [16, 16])
        dst = tl.make_tensor_descriptor(out, [128, 16], [16, 1], [16, 16])
        a = src.load([0, 0]).to(tl.float32)
        dst.store([pid * 16, 0], a * 1.003)

    x = torch.randn(16, 16, dtype=torch.bfloat16, device="cuda")
    dx = torch.zeros_like(x, dtype=torch.float32)
    seed = torch.arange(128 * 16, device="cuda", dtype=torch.float32).reshape(128, 16) / 2048
    vjp = autodiff(scale, fast_math=True)
    for dy in (seed, torch.zeros_like(seed)):
        kernel = vjp[(8,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(dy))
        update = next(l for l in kernel.asm["ttir"].splitlines() if "tt.descriptor_reduce add" in l)
        assert "!tt.tensordesc<16x16xf32>" in update
        torch.testing.assert_close(dx, seed.view(8, 16, 16).sum(0) * 1.003, atol=1.e-6, rtol=1.e-6)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fast_power_sum(dtype, fresh_triton_cache):
    @triton.jit
    def powers(x, y):
        i = tl.program_id(0) * 32 + tl.arange(0, 32)
        v = tl.load(x + i)
        square = v * v
        cube = square * v
        fourth = cube * v
        tl.store(y + 4 * i, square)
        tl.store(y + 4 * i + 1, cube)
        tl.store(y + 4 * i + 2, fourth)
        tl.store(y + 4 * i + 3, v)

    x = torch.linspace(-1.5, 1.5, 64, device="cuda", dtype=dtype)
    seed = torch.arange(256, device="cuda", dtype=dtype).reshape(64, 4) / 64
    incoming = seed.clone()
    a, b, c, d = incoming.T
    expected = 2 * a * x + 3 * b * x**2 + 4 * c * x**3 + d
    adds = []
    for fast in (False, True):
        dx = torch.zeros_like(x)
        reverse = autodiff(powers, zeroed_grad_args="x", fast_math=fast)
        kernel = reverse[(2,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed))
        torch.testing.assert_close(dx, expected)
        assert torch.equal(seed, incoming)
        adds.append(kernel.asm["ttir"].count("arith.addf"))
    assert adds[1] < adds[0]


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fast_common_factor(dtype, fresh_triton_cache):
    @triton.jit
    def products(x, y, p):
        i = tl.program_id(0) * 32 + tl.arange(0, 32)
        v = tl.load(x + i)
        a = tl.load(p + i)
        b = tl.load(p + i + 64)
        c = tl.load(p + i + 128)
        tl.store(y + 3 * i, (v * a) * c)
        tl.store(y + 3 * i + 1, v)
        tl.store(y + 3 * i + 2, (v * b) * c)

    gen = torch.Generator(device="cuda").manual_seed(1729)
    x = torch.randn(64, device="cuda", dtype=dtype, generator=gen)
    p = torch.randn(3, 64, device="cuda", dtype=dtype, generator=gen)
    seed = torch.randn(64, 3, device="cuda", dtype=dtype, generator=gen)
    incoming = seed.clone()
    s, t, u = incoming.T
    expected = (s * p[0] + u * p[1]) * p[2] + t
    products_count = []
    for fast in (False, True):
        dx = torch.zeros_like(x)
        reverse = autodiff(products, zeroed_grad_args="x", fast_math=fast)
        kernel = reverse[(2,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed), Const(p))
        torch.testing.assert_close(dx, expected)
        assert torch.equal(seed, incoming)
        products_count.append(kernel.asm["ttir"].count("arith.mulf"))
    assert products_count[1] < products_count[0]


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("fast", [False, True])
def test_saved_reciprocal_sqrt_guard(fast, fresh_triton_cache):
    @triton.jit
    def inverse(x, y, stat):
        row = tl.program_id(0)
        r = 1.0 / tl.sqrt(tl.load(x + row))
        tl.store(stat + row, r)
        tl.store(y + row, r)

    reverse = autodiff(inverse, fast_math=fast, saved_output_args=("stat",), zeroed_grad_args=("x",))
    for n in (17, 257):
        x = torch.cat((torch.tensor([0., -0.]), torch.logspace(-16, 16, n))).cuda()
        y, stat = torch.empty_like(x), torch.empty_like(x)
        dy = torch.linspace(0.004, 0.5, len(x), device="cuda")
        dx = torch.zeros_like(x)
        grid = (len(x),)
        inverse[grid](x, y, stat)
        seed = dy.clone()
        k = reverse[grid](Duplicated(x, dx), DuplicatedNoNeed.from_seed(dy), Const(stat))
        expected = -0.5 * seed.double() * stat.double() ** 3
        expected[:2] = 0
        assert torch.equal(dy, seed) and torch.equal(y, stat)
        assert ("math.sqrt" in k.asm["ttir"]) != fast
        torch.testing.assert_close(dx.double(), expected, rtol=2.e-6, atol=1.e-28)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("fast", [False, True])
def test_fp64_interleaved_gradient_stores(fast, fresh_triton_cache):
    @triton.jit
    def coordinates(x, y, N: tl.constexpr):
        i = tl.arange(0, 32) + 32 * tl.program_id(0)
        for c in tl.static_range(3):
            j = 3 * i + c
            tl.store(y + j, tl.load(x + j, mask=i < N, other=0.), mask=i < N)

    x = torch.randn((93, 3), dtype=torch.float64, device="cuda")
    dy = torch.randn_like(x)
    dy[0] = torch.tensor([-0., 5.e-324, -5.e-324], dtype=x.dtype, device=x.device)
    for fresh in (True, False):
        dx = torch.full_like(x, 0. if fresh else 0.5)
        expected = dy + dx
        reverse = autodiff(coordinates, fast_math=fast, zeroed_grad_args=("x",) if fresh else ())
        k = reverse[(3,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(dy), x.shape[0])
        assert k.asm["ttir"].count("tt.atomic_rmw") == (0 if fresh else 3)
        assert torch.equal(dx.view(torch.int64), expected.view(torch.int64))


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("rows", [1, 4])
def test_saved_rsqrt_replays_normalized_rows(rows, fresh_triton_cache):
    @triton.jit
    def norm(x, y, means, rstd, ROWS: tl.constexpr, WIDTH: tl.constexpr):
        col = tl.arange(0, WIDTH)
        for i in range(ROWS):
            row = tl.program_id(0) * ROWS + i
            t = tl.load(x + row * WIDTH + col).to(tl.float32)
            mean = vtc.saved_value(tl.sum(t, 0) / WIDTH, tl.load(means + row))
            c = t - mean
            z = tl.sum(c * c, 0) / WIDTH + 1.e-5
            r = vtc.saved_value(tl.rsqrt(z), tl.load(rstd + row))
            tl.store(y + row * WIDTH + col, c * r)

    reverse = autodiff(norm, fast_math=True, zeroed_grad_args=("x",))
    torch.manual_seed(42)
    for _ in range(2):
        x = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
        seed = torch.randn_like(x, dtype=torch.float32)
        dx = torch.zeros_like(seed)
        ref = x.double().requires_grad_()
        mean = ref.mean(1)
        c = ref - mean[:, None]
        r = torch.rsqrt(c.square().mean(1) + 1.e-5)
        expected, = torch.autograd.grad(c * r[:, None], ref, seed.double())
        k = reverse[(8 // rows,)](Duplicated(x, dx), DuplicatedNoNeed.from_seed(seed),
                                  Const(mean.detach().float()), Const(r.detach().float()), rows, 256, num_stages=1)
        torch.testing.assert_close(dx, expected.float(), atol=2.e-6, rtol=2.e-6)
        assert "math.rsqrt" not in k.asm["ttir"]
        assert "ttg.global_scratch_alloc" not in k.asm["ttir"]


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("width", [16, 128])
@pytest.mark.parametrize("clamp", [False, True])
def test_reverse_vector_shift(width, clamp, fresh_triton_cache):
    @triton.jit
    def shift(x, out, N: tl.constexpr, K: tl.constexpr, CLAMP: tl.constexpr):
        i = tl.arange(0, N)
        index = tl.maximum(i - K, 0) if CLAMP else (i + N - K) % N
        value = tl.gather(tl.load(x + i), index, axis=0)
        tl.store(out + i, value)

    x = torch.arange(width, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    incoming = (x % 11) - 3
    diff = autodiff(shift)
    for distance in (1, 2, width - 1):
        index = x.long() - distance
        index = index.clamp_min(0) if clamp else index.remainder(width)
        dx = torch.full_like(x, 2)
        expected = dx.clone().index_add_(0, index, incoming)
        compiled = diff[(1,)](Duplicated(x, dx), Duplicated(y, incoming.clone()), width, distance, clamp)
        torch.testing.assert_close(y, x[index], rtol=0, atol=0)
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)
        assert "scf.for" not in compiled.asm["ttir"]




@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_barrier_shift(fresh_triton_cache):
    @triton.jit
    def shift(x, y, WIDTH: tl.constexpr, ROWS: tl.constexpr):
        col = tl.arange(0, WIDTH)
        tl.store(y + col, tl.load(x + col))
        tl.debug_barrier()
        for i in range(1, ROWS):
            prev = tl.load(y + (i - 1) * WIDTH + (col + 1) % WIDTH)
            tl.store(y + i * WIDTH + col, prev)
            tl.debug_barrier()

    width, rows = 128, 24
    x = torch.arange(width, device="cuda", dtype=torch.float32)
    y = torch.empty((rows, width), device="cuda")
    seed = x + 1
    reverse = autodiff(shift, fast_math=True, zeroed_grad_args="x")
    # Each warp reads a location that the next warp just wrote. A missing
    # reverse barrier can lose contributions before the next iteration.
    for warps in (1, 4):
        for _ in range(3):
            dx = torch.zeros_like(x)
            dy = torch.zeros_like(y)
            dy[-1] = seed
            reverse[(1,)](Duplicated(x, dx), Duplicated(y, dy), width, rows, num_warps=warps)
            torch.testing.assert_close(y[-1], x.roll(1 - rows), rtol=0, atol=0)
            torch.testing.assert_close(dx, seed.roll(rows - 1), rtol=0, atol=0)
            assert torch.count_nonzero(dy) == 0


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("masked", [False, True])
def test_indexed_row_updates(dtype, masked, fresh_triton_cache):
    @triton.jit(do_not_specialize=["column"])
    def picks(x, labels, dense, point, target, column, width, MASK: tl.constexpr):
        row = tl.program_id(0)
        if row == 0:
            return
        base = x + row.to(tl.int64) * width
        i = tl.arange(0, 128)
        values = tl.load(base + i, i < width, other=0.)
        tl.store(dense + row, tl.sum(values.to(tl.float32), 0))
        if MASK:
            value = tl.load(base + column, (column >= 0) & (column < width), other=0.)
        else:
            value = tl.load(base + column)
        tl.store(point + row, value)
        if row % 3 != 0:
            j = tl.load(labels + row)
            valid = (j >= 0) & (j < width)
            tl.store(target + row, tl.load(base + j, valid, other=0.))

    n, w = 8, 91
    x = (torch.arange((n + 1) * w, device="cuda") % 13).reshape(n + 1, w).to(dtype)
    idx = [1, 0, 5, 7, w - 1, w, -2, 2**32 + 5]
    labels = torch.tensor(idx, device="cuda")
    seeds = torch.arange(3 * n, dtype=torch.float32, device="cuda").reshape(3, n) - 7
    diff = autodiff(picks, fast_math=True, zeroed_grad_args="x")
    for column in (5, 0, w - 1, w, -1):
        # Reordering the three additions on a collision loses the unit
        # contribution in narrow types.
        if column == 5:
            seeds[0, 2], seeds[1, 2], seeds[2, 2] = 1, -4096, 4096
        else:
            seeds[0, 2], seeds[1, 2], seeds[2, 2] = -5, 3, 11
        dx = torch.zeros_like(x)
        outputs = [torch.zeros(n, device="cuda", dtype=t) for t in (torch.float32, dtype, dtype)]
        compiled = diff[(n,)](Duplicated(x, dx), Const(labels),
                              *(Duplicated(y, s.to(y.dtype).clone()) for y, s in zip(outputs, seeds, strict=True)),
                              column, w, masked)
        ref = torch.zeros_like(x)
        for row in range(1, n):
            if row % 3 and 0 <= idx[row] < w:
                ref[row, idx[row]] += seeds[2, row]
            if not masked or 0 <= column < w:
                ref.view(-1)[row * w + column] += seeds[1, row]
            ref[row] += seeds[0, row]
        torch.testing.assert_close(dx, ref, atol=0, rtol=0)
        ttir = compiled.asm["ttir"]
        assert ("arith.cmpi uge" in ttir) == (not masked and dtype != torch.float32)
        assert ("tt.atomic_rmw" in ttir) == (not masked)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_saved_nested_reduction(fresh_triton_cache):
    @triton.jit
    def total(x, length, out, cols, BLOCKS: tl.constexpr):
        n = tl.minimum(tl.load(length), 16)
        result = 0.0
        for i in range(n):
            mass = 0.0
            for j in range(BLOCKS):
                c = 16 * j + tl.arange(0, 16)
                a = tl.load(x + i * cols + c, mask=c < cols, other=-float("inf"))
                mass += tl.sum(tl.exp(a), 0)
            result += tl.log(mass)
        tl.store(out, result)

    gen = torch.Generator(device="cuda").manual_seed(42)
    n = torch.tensor([7], device="cuda", dtype=torch.int32)
    reverse = autodiff(total, fast_math=True, saved_output_args="out", zeroed_grad_args="x")
    for cols in (13, 29):
        x = torch.randn((7, cols), device="cuda", generator=gen)
        dx = torch.zeros_like(x)
        y = torch.empty(1, device="cuda")
        blocks = triton.cdiv(cols, 16)
        total[(1,)](x, n, y, cols, blocks)
        saved = y.clone()
        dy = torch.full_like(y, -1.25)
        ref = x.double().requires_grad_()
        value = ref.logsumexp(1).sum()
        (grad,) = torch.autograd.grad(value * dy[0], ref)
        reverse[(1,)](Duplicated(x, dx), Const(n), Duplicated(y, dy), cols, blocks)
        torch.testing.assert_close(y[0], value.float())
        torch.testing.assert_close(y, saved, rtol=0, atol=0)
        torch.testing.assert_close(dx, grad.float(), rtol=2e-6, atol=2e-7)
        assert dy[0] == -1.25


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_logsumexp_tree_keeps_active_maximum(dtype, fresh_triton_cache):
    @triton.jit
    def scores(x, total, shift):
        i = tl.arange(0, 32)
        a = tl.load(x + i)
        b = tl.load(x + 32 + i)
        c = tl.load(x + 64 + i)
        m = tl.maximum(tl.maximum(a, b), c)
        safe = tl.where(m == -float("inf"), 0.0, m)
        mass = tl.exp(a - safe) + tl.exp(b - safe) + tl.exp(c - safe)
        tl.store(total + i, safe + tl.log(mass))
        tl.store(shift + i, safe)

    gen = torch.Generator(device="cuda").manual_seed(12)
    x = torch.randn(3, 32, dtype=dtype, device="cuda", generator=gen)
    x[:, 0] = -float("inf")
    dt, dm = torch.randn(2, 32, dtype=dtype, device="cuda", generator=gen).unbind()
    dt[0] = 0
    total, m, dx = torch.empty_like(dt), torch.empty_like(dm), torch.zeros_like(x)
    ref = x.detach().double().requires_grad_()
    value, peak = ref[:, 1:].logsumexp(0), ref[:, 1:].amax(0)
    (expected,) = torch.autograd.grad((value * dt[1:] + peak * dm[1:]).sum(), ref)
    rev = autodiff(scores, fast_math=True, strong_zero=True)
    rev[(1,)](Duplicated(x, dx), Duplicated(total, dt.clone()), Duplicated(m, dm.clone()))
    assert torch.isneginf(total[0]) and m[0] == 0
    torch.testing.assert_close(total[1:], value.to(dtype))
    torch.testing.assert_close(m[1:], peak.to(dtype))
    torch.testing.assert_close(dx, expected.to(dtype))

    tangent = torch.randn(3, 32, dtype=dtype, device="cuda", generator=gen)
    x[:, 0] = 0.0
    x[0, 0] = 1
    dtotal, dpeak = torch.empty_like(dt), torch.empty_like(dm)
    fwd = fwddiff(scores, fast_math=True)
    fwd[(1,)](Duplicated(x, tangent), Duplicated(total, dtotal), Duplicated(m, dpeak))
    torch.testing.assert_close(dtotal, (x.double().softmax(0) * tangent).sum(0).to(dtype))
    torch.testing.assert_close(dpeak, tangent.gather(0, x.argmax(0, keepdim=True))[0])


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
@pytest.mark.parametrize("active_log", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_selected_log_probabilities(active_log, dtype, fresh_triton_cache):
    @triton.jit
    def scores(x, a, b, log_mass):
        row = tl.program_id(0)
        base = x + row * 128
        values = tl.load(base + tl.arange(0, 128))
        m = tl.max(values, axis=0)
        log = tl.log(tl.sum(tl.exp(values - m), axis=0))
        tl.store(a + row, (tl.load(base + 5) - m) - log)
        tl.store(log_mass + row, log)
        tl.store(b + row, (tl.load(base + 7) - m) - log)

    gen = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn(5, 128, dtype=dtype, device="cuda", generator=gen)
    a, b, log = [torch.empty(5, dtype=dtype, device="cuda") for _ in range(3)]
    sa, sb, sl = [torch.randn(5, dtype=dtype, device="cuda", generator=gen) for _ in range(3)]
    scores[(5,)](x, a, b, log)
    saved = log.clone()
    ref = x.detach().double().requires_grad_()
    centered = ref - ref.amax(1, keepdim=True)
    f = centered.logsumexp(1)
    u, v = centered[:, 5] - f, centered[:, 7] - f
    loss = (u * sa + v * sb + f * sl * active_log).sum()
    (expected,) = torch.autograd.grad(loss, ref)
    dx = torch.zeros_like(x)
    diff = autodiff(scores, fast_math=True, zeroed_grad_args="x", saved_output_args="log_mass")
    selected = Duplicated(log, sl.clone()) if active_log else Const(log)
    compiled = diff[(5,)](Duplicated(x, dx), Duplicated(a, sa.clone()), Duplicated(b, sb.clone()), selected)
    for actual, reference in ((a, u), (b, v), (log, f), (dx, expected)):
        tol = 2e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(actual, reference.to(dtype), atol=tol, rtol=tol)
    torch.testing.assert_close(log, saved, rtol=0, atol=0)
    # An independent seed on the saved shifted log observes its maximum.
    assert compiled.asm["ttir"].count('"tt.reduce"') == (4 if active_log else 2)


@pytest.mark.skipif(not is_cuda(), reason="CUDA is required")
@pytest.mark.skipif(not _has_enzyme(), reason="Enzyme-JAX is required for Triton autodiff")
def test_reverse_loop_with_merged_exits(fresh_triton_cache):
    @triton.jit
    def recurrence(x, length, loss):
        n = tl.load(length)
        if n < 0:
            tl.store(loss, float("nan"))
            return
        if n == 0:
            tl.store(loss, float("inf"))
            return
        n = tl.minimum(n, 8)
        v = tl.full([32], 1.0, tl.float32)
        for i in range(n):
            v = tl.sqrt(v + tl.load(x + 32 * i + tl.arange(0, 32)))
        tl.store(loss, tl.sum(v, 0))

    x = torch.linspace(0.1, 2.0, 256, device="cuda").reshape(8, 32)
    n = torch.empty(1, dtype=torch.int32, device="cuda")
    seed = torch.tensor([-0.75], device="cuda")
    rev = autodiff(recurrence, fast_math=True, zeroed_grad_args="x")
    for count in (5, 0, -1, 8):
        dx = torch.zeros_like(x)
        n.fill_(count)
        rev[(1,)](Duplicated(x, dx), Const(n), DuplicatedNoNeed.from_seed(seed))
        if count > 0:
            ref = x.double().requires_grad_()
            value = 1.0
            for row in ref[:count]:
                value = torch.sqrt(value + row)
            (grad,) = torch.autograd.grad(value.sum() * seed[0], ref)
            torch.testing.assert_close(dx, grad.float(), rtol=2e-6, atol=2e-7)
        else:
            assert torch.count_nonzero(dx) == 0
        assert seed[0] == -0.75
