"""Reuse a row sum and detach a per-row weight in a reverse launch."""

import torch
import triton
import triton.language as tl

import vtc


@triton.jit
def weighted_sum(x, out, totals, BLOCK: tl.constexpr, REVERSE: tl.constexpr):
    row = tl.program_id(0)
    a = tl.load(x + row * BLOCK + tl.arange(0, BLOCK))
    total = tl.sum(a, 0)
    if REVERSE:
        total = vtc.saved_value(total, tl.load(totals + row))
    else:
        tl.store(totals + row, total)
    weight = vtc.stop_gradient(tl.sigmoid(total))
    tl.store(out + row, weight * total * total)


if __name__ == "__main__":
    rows, width = 8, 128
    grid = (rows,)
    reverse = vtc.autodiff(weighted_sum, fast_math=True, zeroed_grad_args=("x",))
    totals = torch.empty(rows, device="cuda")
    out = torch.empty_like(totals)
    torch.manual_seed(42)
    for step in range(2):
        x = torch.randn(rows, width, device="cuda") * 0.1
        weighted_sum[grid](x, out, totals, width, False)
        dx = torch.zeros_like(x)
        seed = torch.randn_like(out)
        reverse[grid](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(seed), vtc.Const(totals), width, True)
        ref = x.double().requires_grad_()
        s = ref.sum(1)
        loss = s.sigmoid().detach() * s.square()
        expected, = torch.autograd.grad(loss, ref, seed.double())
        torch.testing.assert_close(out, loss.float())
        torch.testing.assert_close(dx, expected.float())
        print(f"iteration {step + 1} passed")
