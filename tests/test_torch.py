import inspect
from typing import cast

import pytest
import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def blend_kernel(y, a, b, mask, n, SCALE: tl.constexpr, BLOCK: tl.constexpr = tl.constexpr(32)):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    av = tl.load(a + i, valid, other=0)
    bv = tl.load(b + i, valid, other=0)
    active = tl.load(mask + i, valid, other=0)
    tl.store(y + i, tl.where(active != 0, av * bv * SCALE, av), valid)


def blend_grid(a, b, mask, scale=0.5):
    return (triton.cdiv(a.numel(), 32),)


def blend_args(inputs, outputs, dinputs, doutputs):
    a, b, mask, scale = inputs
    return (vtc.Duplicated(outputs[0], doutputs[0]), vtc.Duplicated(a, dinputs[0]),
            vtc.Duplicated(b, dinputs[1]), vtc.Const(mask), a.numel(), scale)


def blend_launcher(a, b, mask, scale=0.5):
    y = torch.empty_like(a)
    blend_kernel[blend_grid(a, b, mask, scale)](
        y, a, b, mask, a.numel(), SCALE=cast(tl.constexpr, scale), BLOCK=cast(tl.constexpr, 32))
    return y


blend_vjp = (vtc.autodiff(blend_kernel), blend_args)
reverse_only = vtc.torch.autograd(blend_launcher, grid=blend_grid, vjp=blend_vjp)
with_jvp = vtc.torch.autograd(grid=blend_grid, vjp=blend_vjp,
                              jvp=(vtc.fwddiff(blend_kernel), blend_args))(blend_launcher)


def reference(a, b, mask, scale=0.5):
    return torch.where(mask != 0, a.sin() * b * scale, a.sin())


@pytest.mark.parametrize("case", ["inferred", "explicit", "needs_primal", "view", "configured"])
def test_torch_vjp_output_binding(monkeypatch, case):
    @triton.jit
    def kernel(out, x, n: tl.constexpr):
        pass

    activities = ("dup", "dup") if case == "configured" else None
    diff = vtc.autodiff(kernel, arg_activities=activities)
    scheduled = triton.heuristics({"n": lambda meta: meta["out"].val.numel()})(diff)
    sizes = []

    def run(*args, grid, warmup, **kwargs):
        _, _, bound, flat, borrowed, activity = diff._flatten_args(args, kwargs)
        output, seed = flat["out"]
        x, dx = flat["x"]
        assert flat["n"] == (x.numel(),)
        assert bound["out"].shape == x.shape
        assert output.data_ptr() != seed.data_ptr()
        sizes.append(output.numel())
        if activity[0] == "enzyme_dupnoneed":
            assert output.numel() == 1
            assert borrowed == (() if case == "explicit" else ("out",))
            if case == "needs_primal":
                raise vtc._autodiff._RequiredPrimal("still used")
        else:
            assert output.shape == seed.shape == x.shape
        dx.copy_(2 * x * seed)
        seed.zero_()

    monkeypatch.setattr(diff, "run", run)

    def bind(inputs, outputs, dinputs, doutputs):
        output = outputs[0].view_as(inputs[0]) if case == "view" else outputs[0]
        pair = vtc.DuplicatedNoNeed if case == "explicit" else vtc.Duplicated
        return pair(output, doutputs[0]), vtc.Duplicated(inputs[0], dinputs[0])

    @vtc.torch.autograd(grid=(1,), vjp=(scheduled, bind))
    def square(x):
        return x.square()

    x = torch.arange(8.0, requires_grad=True)
    seed = torch.arange(16.0)[::2] if case == "inferred" else torch.arange(8.0)
    original = seed.clone()
    dx, = torch.autograd.grad(square(x), x, seed)
    torch.testing.assert_close(seed, original)
    torch.testing.assert_close(dx, 2 * x * seed)
    assert sizes == {"inferred": [1], "explicit": [1], "needs_primal": [1, 8], "view": [8], "configured": [8]}[case]


def test_torch_inference_requires_direct_pairs():
    x, dx, seed = (torch.empty(8) for _ in range(3))

    def infer(bind, kernel=blend_vjp[0]):
        return vtc.torch._bind_unused_outputs(kernel, bind, (x,), (dx,), (seed,))

    assert infer(lambda xs, ys, dxs, dys: (vtc.Duplicated(ys[0], dxs[0]),)) is None
    assert infer(lambda xs, ys, dxs, dys: (vtc.Duplicated(ys[0], dys[0]), vtc.Const(ys[0]))) is None
    assert infer(lambda *args: pytest.fail("unexpected bind"), kernel=blend_kernel) is None
    assert infer(lambda *args: pytest.fail("unexpected bind"), kernel=vtc.fwddiff(blend_kernel)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_borrowed_seed_launch_checks(monkeypatch):
    from triton.backends.nvidia.driver import CudaLauncher

    a, b = (torch.randn(35, device="cuda", requires_grad=True) for _ in range(2))
    mask = torch.arange(35, device="cuda", dtype=torch.int32) % 2
    y = reverse_only(a, b, mask)
    expected = torch.where(mask != 0, a * b * 0.5, a)
    launch = CudaLauncher.__call__
    seeds = []

    def capture(self, *args):
        # The derivative starts with the output placeholder and its seed.
        seeds.append(args[10].data_ptr())
        return launch(self, *args)

    monkeypatch.setattr(CudaLauncher, "__call__", capture)
    aligned = torch.randn_like(a)
    unaligned = torch.randn(36, device="cuda")[1:]
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16
    for seed in (aligned, a.detach(), unaligned, aligned):
        before = seed.clone()
        grads = torch.autograd.grad(y, (a, b), seed, retain_graph=True)
        assert (seeds[-1] == seed.data_ptr()) == (seed is aligned)
        torch.testing.assert_close(seed, before)
        torch.testing.assert_close(grads, torch.autograd.grad(expected, (a, b), before, retain_graph=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("compile_model", [False, True])
def test_reverse_only(compile_model):
    a = torch.linspace(-1, 1, 70, device="cuda")[::2].requires_grad_()
    b = torch.linspace(0.5, 2, 35, device="cuda", requires_grad=True)
    mask = torch.arange(35, device="cuda", dtype=torch.int32) % 2

    def blend(a, b, mask, scale):
        return reverse_only(a.sin().contiguous(), b, mask, scale=scale)

    op = torch.compile(blend, fullgraph=True, dynamic=True) if compile_model else blend
    y = op(a, b, mask, scale=3.0)
    expected = reference(a, b, mask, scale=3.0)
    torch.testing.assert_close(y, expected)
    seed = torch.linspace(0, 1, 70, device="cuda")[::2]
    original_seed = seed.clone()
    # Reuse the eager graph and exercise the ordinary compiled training path.
    for retain in ([False] if compile_model else [True, False]):
        torch.testing.assert_close(torch.autograd.grad(y, (a, b), seed, retain_graph=retain),
                                   torch.autograd.grad(expected, (a, b), seed, retain_graph=retain))
        torch.testing.assert_close(seed, original_seed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_jvp_opt_in():
    a = torch.linspace(-1, 1, 35, device="cuda")
    b = torch.linspace(0.5, 2, 35, device="cuda")
    mask = torch.arange(35, device="cuda", dtype=torch.int32) % 2
    tangents = (torch.ones_like(a), b)

    def actual(a, b):
        return with_jvp(a.sin().contiguous(), b, mask)

    def expected(a, b):
        return reference(a, b, mask)

    torch.testing.assert_close(torch.func.jvp(actual, (a, b), tangents),
                               torch.func.jvp(expected, (a, b), tangents))
    actual_vjp = torch.func.vjp(actual, a, b)
    ref_vjp = torch.func.vjp(expected, a, b)
    assert len(actual_vjp) == 2
    assert len(ref_vjp) == 2
    y, pullback = actual_vjp
    ref_y, ref_pullback = ref_vjp
    torch.testing.assert_close(y, ref_y)
    torch.testing.assert_close(pullback(a), ref_pullback(a))
    with pytest.raises(NotImplementedError, match="jvp"):
        torch.func.jvp(lambda a: reverse_only(a, b, mask), (a,), (b,))


def test_output_must_be_fresh_and_returned():
    assert tuple(inspect.signature(reverse_only).parameters) == ("a", "b", "mask", "scale")

    @vtc.torch.autograd(grid=(1,), vjp=blend_vjp)
    def invalid(x):
        return x

    with pytest.raises(ValueError, match="fresh output buffer"):
        invalid(torch.ones(1))


@triton.jit
def pair_kernel(x, squared, scaled, factor):
    value = tl.load(x)
    tl.store(squared, value * value)
    tl.store(scaled, tl.load(factor) * value)


@triton.jit
def reordered_kernel(x, scaled, squared, factor):
    pair_kernel(x, squared, scaled, factor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tuple_outputs_and_separate_rules():
    def bind_vjp(inputs, outputs, dinputs, doutputs):
        return (vtc.Duplicated(inputs[0], dinputs[0]),
                vtc.Duplicated(outputs[0], doutputs[0]), vtc.Duplicated(outputs[1], doutputs[1]),
                vtc.Duplicated(inputs[1], dinputs[1]))

    def bind_jvp(inputs, outputs, dinputs, doutputs):
        # Compute the directional derivative in x while holding factor fixed.
        return (vtc.Duplicated(inputs[0], dinputs[0]),
                vtc.Duplicated(outputs[1], doutputs[1]), vtc.Duplicated(outputs[0], doutputs[0]),
                vtc.Const(inputs[1]))

    @vtc.torch.autograd(grid=(1,), vjp=(vtc.autodiff(pair_kernel), bind_vjp),
                        jvp=(vtc.fwddiff(reordered_kernel, tensor_shape=(1,)), bind_jvp))
    def pair(x, *, factor):
        squared, scaled = torch.empty_like(x), torch.empty_like(x)
        pair_kernel[(1,)](x, squared, scaled, factor)
        return squared, scaled

    x = torch.tensor(3.0, device="cuda", requires_grad=True)
    factor = torch.tensor(2.0, device="cuda", requires_grad=True)
    squared, scaled = pair(x, factor=factor)
    dx, dfactor = torch.autograd.grad(squared + 4 * scaled + x, (x, factor))
    torch.testing.assert_close(dx, 2 * x + 4 * factor + 1)
    torch.testing.assert_close(dfactor, 4 * x)
    tangents = torch.func.jvp(lambda x: pair(x, factor=factor), (x,), (torch.ones_like(x),))[1]
    torch.testing.assert_close(tangents, (2 * x, factor))


def test_gradient_row_facts_require_disjoint_storage_and_matching_grid():
    positions = {"x": 0, "stride": 2, "n": 3}
    x, dx = torch.ones(4, 48), torch.zeros(4, 48)

    def infer(grid, stride=48, disjoint=(1,)):
        flat = {"x": (x, dx), "stride": (stride,), "n": (48,)}
        return vtc._autodiff._gradient_rows(grid, positions, flat, ("x",), disjoint)

    assert infer((4, 2)) == vtc._autodiff._GradientRows((1,), (2, 3), 48, 2)
    assert infer((4, 2, 1), stride=16) == vtc._autodiff._GradientRows((1,), (3,), 48, 2)
    assert infer((4, 2), disjoint=()) is None
    for grid in ((3, 2), (4, 2, 2), (4, 0), (4, 2**31), (4, 2, 1, 1)):
        assert infer(grid) is None


@triton.jit
def copy_rows(x, out, stride, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    val = tl.load(x + row * stride + col, mask, other=0)
    tl.store(out + row * width + col, val, mask)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_zeroed_row_gradients(monkeypatch, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is required")
    vjp = vtc.autodiff(copy_rows)
    launch = vjp.run
    kernels = []

    def capture(*args, **kwargs):
        kernel = launch(*args, **kwargs)
        kernels.append(kernel)
        return kernel

    monkeypatch.setattr(vjp, "run", capture)

    def bind(inputs, outputs, dinputs, doutputs):
        x, stride = inputs
        return (vtc.Duplicated(x, dinputs[0]), vtc.Duplicated(outputs[0], doutputs[0]),
                stride, x.shape[1], 32)

    def grid(x, stride):
        return (x.shape[0], triton.cdiv(x.shape[1], 32))

    @vtc.torch.autograd(grid=grid, vjp=(vjp, bind))
    def copy(x, stride):
        out = torch.empty_like(x)
        copy_rows[grid(x, stride)](x, out, stride, x.shape[1], 32)
        return out

    # All these scalar values have the same Triton divisibility. A cached
    # direct store must not be reused when the rows start overlapping.
    x = torch.randn((4, 48), device="cuda", dtype=dtype, requires_grad=True)
    original = x.detach().clone()
    seed = torch.ones_like(x)
    for stride in (48, 16, 48):
        y = copy(x, stride)
        (dx,) = torch.autograd.grad(y, x, seed)
        expected = torch.zeros_like(x)
        for i in range(x.shape[0]):
            expected.flatten()[i * stride:i * stride + 48] += 1
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)
        assert ("tt.atomic_rmw" in kernels[-1].asm["ttir"]) == (stride != 48)
        torch.testing.assert_close(x, original)
        assert (seed == 1).all()
    assert kernels[0] is kernels[-1]

    # Same input and launch, but raw VTC has to accumulate a prior gradient.
    dx = torch.full_like(x, 7)
    vjp[grid(x, 48)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed(y, seed.clone()), 48, 48, 32)
    assert "tt.atomic_rmw" in kernels[-1].asm["ttir"]
    assert (dx == 8).all()

    # Compare the raw CUDA atomic against the generated store, including
    # the sign of zero and the different FP32 subnormal behavior.
    tiny = torch.finfo(dtype).tiny
    seed[0, :8] = torch.tensor([0., -0., tiny, -tiny, tiny / 2, -tiny / 2, torch.inf, -torch.inf],
                               dtype=dtype, device=x.device)
    dx.zero_()
    vjp[grid(x, 48)](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed(y, seed.clone()), 48, 48, 32)
    (actual,) = torch.autograd.grad(copy(x, 48), x, seed)
    assert torch.equal(actual.view(torch.int16), dx.view(torch.int16))
