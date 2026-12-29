from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_cuda

import vtc

pytestmark = pytest.mark.skipif(not is_cuda(), reason="CUDA is required")


@pytest.fixture
def fresh_cache(tmp_path):
    with triton.knobs.cache.scope(), triton.knobs.runtime.scope(), triton.knobs.autotuning.scope():
        triton.knobs.cache.dir = str(tmp_path)
        triton.knobs.autotuning.cache = False
        yield


@triton.jit
def product(x, y, out, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < N, other=0.0)
    b = tl.load(y + i, mask=i < N, other=0.0)
    tl.store(out + i, a * b, mask=i < N)


def grid(meta):
    return (triton.cdiv(meta["N"], meta["BLOCK"]),)


def make_tuner(bench, **options):
    configs = [triton.Config({"BLOCK": n}, num_warps=1) for n in [64, 128]]
    return triton.autotune(configs=configs, key=["N"], do_bench=bench, **options)(product)


@pytest.mark.parametrize("disk", [False, True])
def test_independent_autotune_and_prefilled_gradients(disk, fresh_cache):
    n = 257
    x = torch.randn(n, device="cuda")
    y = torch.randn_like(x)
    seed = torch.randn_like(x)
    dy = torch.full_like(x, 0.5)
    out = torch.empty_like(x)
    dx = torch.zeros_like(x)
    calls = []

    def bench(call, quantiles):
        calls.append(quantiles)
        for _ in range(2):
            call()
            # Neither trial can commit a gradient or consume a seed.
            if len(calls) > 2:
                torch.testing.assert_close(dx, torch.zeros_like(dx))
                torch.testing.assert_close(dy, torch.full_like(dy, 0.5))
                torch.testing.assert_close(incoming, seed)
        return [2.0 - len(calls) % 2] * len(quantiles)

    def prune(configs, named_args, **_):
        assert named_args["x"] is x
        assert named_args["y"] is y
        return configs

    tuned = make_tuner(bench, cache_results=disk, prune_configs_by={"early_config_prune": prune})
    tuned[grid](x, y, out, N=n)
    torch.testing.assert_close(out, x * y)
    assert len(calls) == 2
    reverse = vtc.autodiff(tuned, fast_math=True, zeroed_grad_args=("x",))
    assert reverse.primal is tuned
    incoming = seed.clone()
    for _ in range(2):
        incoming.copy_(seed)
        dx.zero_()
        dy.fill_(0.5)
        reverse[grid](vtc.Duplicated(x, dx), vtc.Duplicated(y, dy), out=vtc.Duplicated(out, incoming), N=n)
        torch.testing.assert_close(dx, seed * y)
        torch.testing.assert_close(dy, 0.5 + seed * x)
        torch.testing.assert_close(incoming, torch.zeros_like(seed))
    assert len(calls) == 4
    assert reverse.best_config.kwargs["BLOCK"] == 64
    assert len(tuned.cache) == 1
    if disk:
        second = vtc.autodiff(tuned, fast_math=True, zeroed_grad_args=("x",))
        dx.zero_()
        incoming.copy_(seed)
        second[grid](vtc.Duplicated(x, dx), vtc.Duplicated(y, dy), out=vtc.Duplicated(out, incoming), N=n)
        torch.testing.assert_close(dx, seed * y)
        assert len(calls) == 4


def test_autotune_inferred_seed_and_specializations(fresh_cache):
    x = torch.randn(256, device="cuda", dtype=torch.float16)
    y = torch.randn_like(x)
    seed = torch.randn_like(x)
    before = seed.clone()
    calls = []

    def bench(call, quantiles):
        calls.append(quantiles)
        call()
        call()
        return [1.0] * len(quantiles)

    reverse = vtc.autodiff(make_tuner(bench, reset_to_zero=["out"]), fast_math=True)
    for dtype in (x.dtype, torch.float32, x.dtype):
        dx = torch.zeros_like(x, dtype=dtype)
        reverse[grid](vtc.Duplicated(x, dx), vtc.Const(y), vtc.DuplicatedNoNeed.from_seed(seed), x.numel())
        torch.testing.assert_close(seed, before)
        torch.testing.assert_close(dx, (seed * y).to(dtype))
    assert len(calls) == 4
    dx, dy = torch.zeros_like(x), torch.zeros_like(y)
    reverse[grid](vtc.Duplicated(x, dx), vtc.Duplicated(y, dy), vtc.DuplicatedNoNeed.from_seed(seed), x.numel())
    assert len(calls) == 6
    torch.testing.assert_close(dy, seed * x)
    torch.testing.assert_close(seed, before)


def test_autotune_warmup_and_tuning_failure(fresh_cache):
    def bench(call, quantiles):
        call()
        raise RuntimeError("bad timer")

    diff = vtc.autodiff(make_tuner(bench), fast_math=True)
    x = torch.randn(128, device="cuda")
    y = torch.randn_like(x)
    dx = torch.ones_like(x)
    incoming = torch.ones_like(x)
    args = (vtc.Duplicated(x, dx), vtc.Const(y), vtc.Duplicated(torch.empty_like(x), incoming), x.numel())
    assert len(diff.warmup(*args, grid=grid)) == 2
    with pytest.raises(RuntimeError, match="bad timer"):
        diff[grid](*args)
    torch.testing.assert_close(dx, torch.ones_like(dx))
    torch.testing.assert_close(incoming, torch.ones_like(incoming))


def test_autotune_jvp_and_primal_hooks(fresh_cache):
    n = 128
    x = torch.randn(n, device="cuda")
    y = torch.randn_like(x)
    z = torch.empty_like(x)
    v = torch.randn_like(x)
    tangent = torch.zeros_like(x)
    calls = []

    def bench(call, quantiles):
        calls.append(True)
        call()
        torch.testing.assert_close(tangent, torch.zeros_like(tangent))
        return [1.0] * len(quantiles)

    def pre(args, reset_only=False):
        assert args["x"] is x
        assert args["out"] is z

    tuned = make_tuner(bench, pre_hook=pre)
    jvp = vtc.fwddiff(tuned, fast_math=True)
    for _ in range(2):
        jvp[grid](vtc.Duplicated(x, v), vtc.Const(y), vtc.Duplicated(z, tangent), N=n)
        torch.testing.assert_close(tangent, v * y)
        torch.testing.assert_close(z, x * y)
    assert len(calls) == 2


def test_autotune_preserves_views_and_inplace_primal(fresh_cache):
    @triton.jit
    def inplace(x, factor, BLOCK: tl.constexpr):
        col = tl.arange(0, BLOCK)
        value = tl.load(x + col)
        tl.store(x + col, value * factor)

    x = torch.arange(128, device="cuda", dtype=torch.float32)
    original = x.clone()
    seed = torch.arange(160, device="cuda", dtype=torch.float32)
    before = seed.clone()

    def bench(call, quantiles):
        call()
        torch.testing.assert_close(seed, before)
        torch.testing.assert_close(x, original)
        return [1.0] * len(quantiles)

    tuned = triton.autotune(configs=[triton.Config({"BLOCK": 128}, num_warps=w) for w in (1, 2)],
                            key=[], restore_value=["x"], do_bench=bench)(inplace)
    reverse = vtc.autodiff(tuned, fast_math=True)
    reverse[(1,)](vtc.Duplicated(x, seed[16:-16]), 2.0)
    torch.testing.assert_close(x, original * 2)
    before[16:-16] *= 2
    torch.testing.assert_close(seed, before)


def test_autotune_saved_output(fresh_cache):
    n = 128
    x = torch.randn(n, device="cuda")
    y = torch.randn_like(x)
    out = x * y
    dx = torch.zeros_like(x)
    seed = torch.randn_like(x)
    original = seed.clone()

    def bench(call, quantiles):
        call()
        call()
        return [1.0] * len(quantiles)

    with pytest.raises(ValueError, match="reset a saved output"):
        vtc.autodiff(make_tuner(bench, reset_to_zero=["out"]), saved_output_args=("out",))
    reverse = vtc.autodiff(make_tuner(bench), saved_output_args=("out",), fast_math=True)
    reverse[grid](vtc.Duplicated(x, dx), vtc.Const(y), vtc.Duplicated(out, seed), n)
    torch.testing.assert_close(dx, original * y)
    torch.testing.assert_close(seed, original)
    torch.testing.assert_close(out, x * y)


def test_autotune_scalar_jvp(fresh_cache):
    @triton.jit
    def scale(x, y, alpha, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(y + i, tl.load(x + i) * alpha)

    def bench(call, quantiles):
        call()
        return [1.0] * len(quantiles)

    configs = [triton.Config({"BLOCK": 128}, num_warps=w) for w in (1, 2)]
    jvp = vtc.fwddiff(triton.autotune(configs=configs, key=[], do_bench=bench)(scale), fast_math=True)
    x = torch.randn(128, device="cuda")
    y = torch.empty_like(x)
    dy = torch.empty_like(x)
    jvp[(1,)](vtc.Const(x), vtc.Duplicated(y, dy), vtc.Duplicated(1.5, 0.25))
    torch.testing.assert_close(y, x * 1.5)
    torch.testing.assert_close(dy, x * 0.25)
