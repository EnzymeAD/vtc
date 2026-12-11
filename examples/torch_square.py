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


@vtc.torch.autograd(jvp=True)
def square(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    # The mask also handles empty tensors in a single launch.
    grid = (max(1, triton.cdiv(n, BLOCK)),)
    square_kernel[grid](x, y, n, BLOCK=cast(tl.constexpr, BLOCK))
    return y


if __name__ == "__main__":
    x = torch.tensor([1., 2., 3.], device="cuda", requires_grad=True)
    y = square(x)
    y.sum().backward()
    assert x.grad is not None
    direction = x.new_tensor([1., 0., -1.])
    tangent = torch.func.jvp(square, (x,), (direction,))[1]
    torch.testing.assert_close(tangent, 2 * x * direction)
    print("square(x) =", y.tolist())
    print("x.grad =", x.grad.tolist())
    print("JVP =", tangent.tolist())
