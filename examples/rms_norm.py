"""Row-wise RMS normalization with the same launch for forward and reverse."""

import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def kernel(x, out, n, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * n + col
    a = tl.load(x + offset, mask=col < n, other=0.0)
    scale = tl.rsqrt(tl.sum(a * a, axis=0) / n + 1e-5)
    tl.store(out + offset, a * scale, mask=col < n)


def grid(x):
    return (x.shape[0],)


def bind(inputs, outputs, dinputs, doutputs):
    x, = inputs
    n = x.shape[1]
    return (vtc.Duplicated(x, dinputs[0]),
            vtc.Duplicated(outputs[0], doutputs[0]),
            n, triton.next_power_of_2(n))


@vtc.torch.autograd(grid=grid, vjp=(vtc.autodiff(kernel), bind))
def rms_norm(x):
    """Normalize each row of a contiguous float32 CUDA matrix."""
    out = torch.empty_like(x)
    n = x.shape[1]
    kernel[grid(x)](x, out, n, BLOCK=triton.next_power_of_2(n))
    return out


if __name__ == "__main__":
    torch.manual_seed(42)
    for width in [128, 257]:
        x = torch.randn((7, width), device="cuda", requires_grad=True)
        y = rms_norm(x)
        ref = torch.nn.functional.rms_norm(x, (width,), eps=1e-5)
        torch.testing.assert_close(y, ref)
        # Reuse the graph with a zero seed to catch stale gradients.
        for seed in (torch.randn_like(y), torch.zeros_like(y)):
            dx, = torch.autograd.grad(y, x, seed.clone(), retain_graph=True)
            expected, = torch.autograd.grad(ref, x, seed, retain_graph=True)
            torch.testing.assert_close(dx, expected)
        print(f"width {width} passed forward and both backward checks")
