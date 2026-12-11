import inspect
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def blend_kernel(y, a, b, mask, n, SCALE: tl.constexpr, BLOCK: tl.constexpr = 32):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    av = tl.load(a + i, valid, other=0)
    bv = tl.load(b + i, valid, other=0)
    active = tl.load(mask + i, valid, other=0)
    tl.store(y + i, tl.where(active != 0, av * bv * SCALE, av), valid)


def blend_launcher(a, b, mask, scale=0.5):
    # PyTorch owns differentiation through preprocessing ahead of the launch.
    a = a.sin().contiguous()
    y = torch.empty_like(a)
    n = a.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    blend_kernel[grid](y, a, b=b, mask=mask, n=n, SCALE=scale)
    return y


reverse_only = vtc.torch.autograd(blend_launcher)
with_jvp = vtc.torch.autograd(jvp=True)(blend_launcher)


def reference(a, b, mask, scale=0.5):
    return torch.where(mask != 0, a.sin() * b * scale, a.sin())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("compile_model", [False, True])
def test_reverse_only(compile_model):
    a = torch.linspace(-1, 1, 70, device="cuda")[::2].requires_grad_()
    b = torch.linspace(0.5, 2, 35, device="cuda", requires_grad=True)
    mask = torch.arange(35, device="cuda", dtype=torch.int32) % 2
    op = torch.compile(reverse_only, fullgraph=True, dynamic=True) if compile_model else reverse_only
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
        return with_jvp(a, b, mask)

    def expected(a, b):
        return reference(a, b, mask)

    torch.testing.assert_close(torch.func.jvp(actual, (a, b), tangents),
                               torch.func.jvp(expected, (a, b), tangents))
    y, pullback = torch.func.vjp(actual, a, b)
    ref_y, ref_pullback = torch.func.vjp(expected, a, b)
    torch.testing.assert_close(y, ref_y)
    torch.testing.assert_close(pullback(a), ref_pullback(a))
    with pytest.raises(NotImplementedError, match="jvp"):
        torch.func.jvp(lambda a: reverse_only(a, b, mask), (a,), (b,))


def test_output_must_be_fresh_and_returned():
    assert tuple(inspect.signature(reverse_only).parameters) == ("a", "b", "mask", "scale")

    @vtc.torch.autograd
    def invalid(x):
        blend_kernel[(1,)](x, x, x, x, x.numel(), SCALE=1)
        return x

    with pytest.raises(ValueError, match="fresh output buffer"):
        invalid(torch.ones(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_capture_uses_live_closure_and_requires_one_launch():
    kernels = SimpleNamespace(blend=blend_kernel)
    scale = 2.0

    @vtc.torch.autograd
    def apply(x, mask, *, launches=1):
        result = torch.empty_like(x)
        for _ in range(launches):
            kernels.blend[(1,)](result, x, x, mask, x.numel(), SCALE=scale)
        return result

    x = torch.arange(8, device="cuda", dtype=torch.float32, requires_grad=True)
    mask = torch.ones_like(x, dtype=torch.int32)
    scale = 3.0
    y = apply(x, mask)
    torch.testing.assert_close(y, scale * x.square())
    (dx,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(dx, 2 * scale * x)
    for count in (0, 2):
        with pytest.raises(ValueError, match="exactly one kernel launch"):
            apply(x, mask, launches=count)
