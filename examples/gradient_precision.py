"""Accumulate a shared BF16 input's gradient in FP32 over two launches."""

import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def affine(w, y, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    weight = tl.load(w + col).to(tl.float32)
    tl.store(y + row * WIDTH + col, weight * 1.0003)


if __name__ == "__main__":
    torch.manual_seed(42)
    rows, width = 32, 128
    w = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    dw = torch.zeros_like(w, dtype=torch.float32)
    expected = dw.double()
    reverse = vtc.autodiff(affine, fast_math=True)
    for step in range(2):
        seed = torch.rand(rows, width, device="cuda")
        reverse[(rows,)](vtc.Duplicated(w, dw), vtc.DuplicatedNoNeed.from_seed(seed), width)
        expected += seed.double().sum(0) * 1.0003
        torch.testing.assert_close(dw, expected.float())
        print(f"iteration {step + 1} passed")
