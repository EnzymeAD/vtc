"""Differentiate a sum of partial products without rebuilding the sum."""

import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def reduction(x, w, out, WIDTH: tl.constexpr):
    col = tl.arange(0, WIDTH)
    index = tl.program_id(0) * WIDTH + col
    value = tl.load(x + index) * tl.load(w + index)
    tl.atomic_add(out + col, value, sem="relaxed")


if __name__ == "__main__":
    torch.manual_seed(42)
    rows, width = 8, 128
    x = torch.randn((rows, width), device="cuda")
    w = torch.randn_like(x)
    dx = torch.zeros_like(x)
    reverse = vtc.autodiff(reduction)
    for step in range(2):
        seed = torch.randn(width, device="cuda")
        before = seed.clone()
        dx.zero_()
        reverse[(rows,)](vtc.Duplicated(x, dx), vtc.Const(w), vtc.DuplicatedNoNeed.from_seed(seed), width)
        torch.testing.assert_close(dx, w * before)
        assert torch.equal(seed, before)
        print(f"iteration {step + 1} passed")
