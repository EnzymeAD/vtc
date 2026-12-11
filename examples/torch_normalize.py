"""First-order PyTorch AD for x / x.sum() on a small float32 CUDA vector."""

from typing import cast

import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def normalize_fwd_kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(y + i, a / tl.sum(a, axis=0), mask=i < n)


def normalize_args(inputs, outputs, dinputs, doutputs):
    x, = inputs
    n = x.numel()
    return (vtc.Duplicated(x, dinputs[0]), vtc.Duplicated(outputs[0], doutputs[0]),
            n, triton.next_power_of_2(n))


@vtc.torch.autograd(grid=(1,),
                    vjp=(vtc.autodiff(normalize_fwd_kernel), normalize_args),
                    jvp=(vtc.fwddiff(normalize_fwd_kernel), normalize_args))
def _normalize(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    block = cast(tl.constexpr, triton.next_power_of_2(n))
    normalize_fwd_kernel[(1,)](x, y, n, BLOCK=block)
    return y


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Divide a vector by its nonzero sum using a single Triton program."""
    if not x.is_cuda or x.dtype != torch.float32 or x.ndim != 1:
        raise ValueError("normalize expects a 1-D float32 CUDA tensor")
    n = x.numel()
    if not 1 <= n <= 4096:
        raise ValueError("the one-block example supports 1–4096 elements")
    return _normalize(x.contiguous())


if __name__ == "__main__":
    x = torch.tensor([1., 2., 3.], device="cuda", requires_grad=True)
    y = normalize(x)
    seed = y.new_tensor([1., 0., 0.])

    y.backward(gradient=seed)  # Select y[0] and accumulate its gradient in x.grad.
    pullback = torch.func.vjp(normalize, x)[1]
    (grad_x,) = pullback(seed)
    tangent_y = torch.func.jvp(normalize, (x,), (seed,))[1]  # Perturb x[0].

    torch.testing.assert_close(y, x / 6)
    torch.testing.assert_close(grad_x, x.new_tensor([5., -1., -1.]) / 36)
    torch.testing.assert_close(x.grad, grad_x)
    torch.testing.assert_close(tangent_y, x.new_tensor([5., -2., -3.]) / 36)
    print("normalize(x):", y.tolist())
    print("VJP (gradient of y[0]):", grad_x.tolist())
    print("JVP (perturb x[0]):", tangent_y.tolist())
