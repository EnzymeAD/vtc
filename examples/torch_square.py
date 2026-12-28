"""Differentiate an elementwise square on a float32 CUDA tensor."""

from typing import cast

import torch
import triton
import triton.language as tl

import vtc

@triton.jit
def square_kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(y + i, value * value, mask=i < n)


BLOCK = 256


def square_grid(x):
    return (max(1, triton.cdiv(x.numel(), BLOCK)),)


def square_args(inputs, outputs, dinputs, doutputs):
    x, = inputs
    return (vtc.Duplicated(x, dinputs[0]), vtc.Duplicated(outputs[0], doutputs[0]),
            x.numel(), BLOCK)


@vtc.torch.autograd(grid=square_grid,
                    vjp=(vtc.autodiff(square_kernel), square_args),
                    jvp=(vtc.fwddiff(square_kernel), square_args))
def _square(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    n = x.numel()
    # The mask also handles empty tensors in a single launch.
    square_kernel[square_grid(x)](x, y, n, BLOCK=cast(tl.constexpr, BLOCK))
    return y


def square(x: torch.Tensor) -> torch.Tensor:
    return _square(x.contiguous())


if __name__ == "__main__":
    x = torch.tensor([1., 2., 3.], device="cuda", requires_grad=True)
    y = square(x)
    y.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(y, x.square())
    torch.testing.assert_close(x.grad, 2 * x)
    direction = x.new_tensor([1., 0., -1.])
    tangent = torch.func.jvp(square, (x,), (direction,))[1]
    torch.testing.assert_close(tangent, 2 * x * direction)
    print("square(x) =", y.tolist())
    print("x.grad =", x.grad.tolist())
    print("JVP =", tangent.tolist())
