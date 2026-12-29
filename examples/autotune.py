"""Independently tune a Triton kernel and its reverse derivative."""

import torch
import triton
import triton.language as tl

import vtc


@triton.autotune(configs=[triton.Config({"BLOCK": b}) for b in (128, 256)], key=["n"])
@triton.jit
def square(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(y + i, value * value, mask=i < n)


def grid(meta):
    return (triton.cdiv(meta["n"], meta["BLOCK"]),)


if __name__ == "__main__":
    torch.manual_seed(42)
    reverse = vtc.autodiff(square, fast_math=True)
    x = torch.randn(65537, device="cuda")
    y = torch.empty_like(x)
    square[grid](x, y, x.numel())
    torch.testing.assert_close(y, x.square())
    dx = torch.zeros_like(x)
    expected = dx.double()
    for _ in range(2):
        seed = torch.randn_like(y)
        expected += 2 * x.double() * seed.double()
        reverse[grid](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), x.numel())
        torch.testing.assert_close(dx, expected.float())
    print("Primal", square.best_config)
    print("Reverse", reverse.best_config)
