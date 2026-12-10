"""Differentiate an elementwise square on a float32 CUDA tensor."""

import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def square_kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(y + i, value * value, mask=i < n)


square_ad = vtc.autodiff(square_kernel)
BLOCK = 256


@torch.library.triton_op("demo::square", mutates_args=())
def square(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n:
        torch.library.wrap_triton(square_kernel)[(triton.cdiv(n, BLOCK),)](x, y, n, BLOCK=BLOCK)
    return y


@torch.library.custom_op("demo::square_vjp", mutates_args=())
def square_vjp(x: torch.Tensor, grad_y: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    grad_x = torch.zeros_like(x)
    n = x.numel()
    if n:
        # Combined reverse needs an output buffer and can consume its seed.
        y = torch.empty_like(x)
        seed = grad_y.clone(memory_format=torch.contiguous_format)
        square_ad[(triton.cdiv(n, BLOCK),)](
            vtc.Duplicated(x, grad_x), vtc.Duplicated(y, seed), n, BLOCK=BLOCK
        )
    return grad_x


@square_vjp.register_fake
def square_vjp_shape(x, grad_y):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def backward(ctx, grad_y):
    (x,) = ctx.saved_tensors
    return square_vjp(x, grad_y)


square.register_autograd(backward, setup_context=setup_context)


if __name__ == "__main__":
    x = torch.tensor([1., 2., 3.], device="cuda", requires_grad=True)
    y = square(x)
    y.sum().backward()
    print("square(x) =", y.tolist())
    print("x.grad =", x.grad.tolist())
