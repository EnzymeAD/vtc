"""Differentiate a loss through a linear layer and VTC normalization."""

from typing import cast

import torch
from torch import nn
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
def normalize(x: torch.Tensor) -> torch.Tensor:
    # """Divide a vector by its nonzero sum using a single Triton program."""
    # if not x.is_cuda or x.dtype != torch.float32 or x.ndim != 1:
    #     raise ValueError("normalize expects a 1-D float32 CUDA tensor")
    n = x.numel()
    # if not 1 <= n <= 4096:
    #     raise ValueError("the one-block example supports 1–4096 elements")

    y = torch.empty_like(x)
    block = cast(tl.constexpr, triton.next_power_of_2(n))
    normalize_fwd_kernel[(1,)](x, y, n, BLOCK=block)
    return y


class NormalizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(normalize(x.contiguous()))


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = NormalizedLinear(3, 2).cuda()
    x = torch.tensor([1., 2., 3.], device="cuda", requires_grad=True)
    target = x.new_tensor([1., 0.])

    prediction = layer(x)
    loss = nn.functional.mse_loss(prediction, target)
    loss.backward()  # PyTorch passes the gradient from Linear to normalize's VJP.
    print("loss:", loss.item())
    print("d(loss)/dx:", x.grad)

    # Check the original input gradient using the same weights and PyTorch ops.
    ref_prediction = layer.linear(x / x.sum())
    ref_loss = nn.functional.mse_loss(ref_prediction, target)
    (ref_grad,) = torch.autograd.grad(ref_loss, x)
    torch.testing.assert_close(prediction, ref_prediction)
    torch.testing.assert_close(x.grad, ref_grad)
