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
