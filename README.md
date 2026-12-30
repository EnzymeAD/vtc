# vtc

vtc differentiates Triton kernels at the MLIR level with Enzyme. It exposes
`vtc.fwddiff(kernel)` for forward mode and `vtc.autodiff(kernel)` for combined
reverse mode. Both take the same launch grid as the original Triton kernel.

## Try VTC with your coding agent

From your own project, give your agent the path to this checkout or an
extracted VTC wheel bundle and paste this request. Replace the path and
operator name.

> Read /path/to/vtc/skills/use-vtc/SKILL.md. Check my environment and set up
> VTC for this project. Use it for the backward of my `rms_norm` launcher.
> Keep the forward and compare outputs and gradients against the original.

For setup alone, ask the agent to stop after `python scripts/check.py`.
The check uses Python’s `packaging` library to verify versions, then
runs a CUDA square kernel, backward and a forward derivative.
It makes no package changes. For repeated use, copy the
[use-vtc directory](skills/use-vtc) into your project's `.agents/skills/`
(Codex) or `.claude/skills/` (Claude Code). Keep the checkout or bundle path available.

[Install manually](#install) · [PyTorch example](examples/torch_square.py) · [Raw launches](docs/autodiff.rst)

## Performance history

[Time by commit](https://enzymead.github.io/vtc/benchmarks/) · [Speedup figure](https://enzymead.github.io/vtc/benchmarks/#speedups) · [Download PNG](https://enzymead.github.io/vtc/benchmarks/speedups.png) · [Timings as JSON](https://enzymead.github.io/vtc/benchmarks/state.json) · [Actions runs](https://github.com/EnzymeAD/vtc/actions/workflows/benchmarks.yml)

Each push to `main` queues its tip against the then-current
[vtc-bench](https://github.com/vimarsh6739/vtc-bench/tree/main/benchmarks/dashboard)
quick suite on a Modal H100. See [runner setup](https://github.com/vimarsh6739/vtc-bench/tree/main/benchmarks/dashboard#actions-runners)
for private runs. The [FLA group](https://enzymead.github.io/vtc/benchmarks/#benchmark-fla)
includes Based attention, cross-entropy and GRPO. Charts record both Git commits. Speedup divides
handwritten time by VTC time. Values above 1× favor VTC. The charts, PNG
and timing data are public. The [results branch](https://github.com/EnzymeAD/vtc/tree/benchmark-results)
also contains a self-contained HTML copy with additional run details.

Use **VTC benchmarks → Run workflow → auth** on `main` to check access to
VTC, vtc-bench, the two FLA pins, Modal and GitHub Pages without starting a build or GPU
or changing results. **Refresh** republishes saved measurements. **Quick**
measures again with the latest benchmarks. Clear the `VTC_BENCHMARKS`
repository variable to pause GPU runs.

CI reads the Enzyme pin from the pushed VTC commit. If the wheel is missing,
Modal checks the public Enzyme-JAX tag against the pinned revision and builds
it on CPU before requesting an H100. The build is limited to two hours,
16 cores and 64 GiB. A failed run leaves earlier measurements intact.

## Kernel optimizations

Both [default pipelines](docs/autodiff.rst#choosing-the-ad-pass-pipeline) run
`enzyme-triton-opt` before and after differentiation.
When a short loop accumulates a matrix only to sum its rows, the optimizer
can carry an FP32 vector instead. This changes the order of addition when
the loop permits reassociation.
Reverse AD automatically reloads eligible immutable inputs on disjoint
CUDA PyTorch storage. Views sharing an allocation keep their saved tiles.
For shared FP32 gradients such as LayerNorm and RMSNorm weights, reverse AD
also sums contributions along a broadcast axis before the atomic add by
default. Other programs can still update the same feature.
For an FP16 or BF16 input, pass `vtc.Duplicated(x, dx)` with an FP32
CUDA gradient to accumulate in FP32 without copying the input. Match
shape and element strides and use aligned, disjoint storage. See
[gradient precision](examples/gradient_precision.py).
Matched dot reductions, including contributions to gradient atomic adds
and TMA reductions, use FP16 or BF16 operands and FP32 dot accumulation.
The destination determines the precision of the final update. Check the [precision and rounding limits](docs/autodiff.rst#per-kernel-optimization-options).
Set `fast_math=True` to treat a shared softmax or log-softmax maximum as
constant during AD. For FP32 log-softmax the derivative then uses the
normalized log probabilities directly. In reverse mode a gradient dot
can use an FP16 or BF16 copy of an FP32 loop state or recover a negated
FP16 or BF16 operand. The state and dot accumulator stay FP32.
This option also uses Triton's `num_stages` to
issue independent recurrent loads early.
This can change reduction rounding and increase register pressure.
For FP32 and FP64 polynomial outputs passed as `DuplicatedNoNeed`,
fast math can also share products across output columns before reverse AD.
Check derivative accuracy on your input range when enabling this option.
Use `vtc.DuplicatedNoNeed(output, seed)` for a disjoint, write-only output
when you need only the gradients. Use `vtc.Duplicated(output, seed)` to keep
the primal result. With a CUDA PyTorch cotangent, pass
`vtc.DuplicatedNoNeed.from_seed(seed)` to omit the output and preserve the seed.
When the forward has already filled a disjoint write-only output, name
it in `vtc.autodiff(kernel, saved_output_args=("out",))`. Pass
`vtc.Duplicated(out, seed)` for an active result or `vtc.Const(out)` for
a passive one. The direct reverse launch preserves the output and any
incoming seed.
If you initialize dQ, dK and dV to zero before every launch, use
`vtc.autodiff(kernel, zeroed_grad_args=("q", "k", "v"))` with the kernel's
input names. When one program owns a gradient tile, the first write can
skip loading the old gradient. Later loops still add to that tile.
The caller must still zero these buffers before each independent launch.
Shared updates can read the old value and masks can leave elements
untouched. Omit `zeroed_grad_args` to accumulate into existing gradients.

Pass a kernel decorated with `@triton.autotune` directly to `autodiff` or
`fwddiff` to tune derivatives independently. VTC gives tuning trials
private PyTorch derivative buffers. See [autotuning](examples/autotune.py).

For masked operations with invalid values on inactive lanes, enable strong
zero with `vtc.autodiff(kernel, strong_zero=True)`. This option is off by
default in both modes.

Inside a kernel, `vtc.stop_gradient(x)` detaches a single use.
`vtc.saved_value(expr, saved)` lets reverse use an equivalent value
while differentiating `expr`. The [worked example](examples/saved_value.py)
checks both annotations across two calls.

## Install

VTC requires the Triton-enabled `enzyme-ad` wheel pinned in
[`pyproject.toml`](pyproject.toml). To build it, activate your Python
environment and run these commands from the VTC checkout. Git, Bazel and
the [Enzyme-JAX build prerequisites](https://github.com/EnzymeAD/Enzyme-JAX/blob/8358344de9cdcf5c20805e11047889f58d117ad7/README.md#building-from-source)
must already be installed.

```sh
python scripts/install_enzyme.py
python -m pip install -e .
```

For uv, use the Python interpreter in your activated environment.

```sh
python scripts/install_enzyme.py --uv
uv pip install -e .
```

Use `-e '.[torch]'` to include PyTorch or `-e '.[test]'` for PyTorch and pytest.
If you have the matching compiler wheel, skip the build and run
`python -m pip install --find-links /path/to/wheels -e .`.

### Build the compiler from Git

The [installer](scripts/install_enzyme.py) uses the
[wheel build at `8358344de`](https://github.com/EnzymeAD/Enzyme-JAX/commit/8358344de9cdcf5c20805e11047889f58d117ad7)
from [`vim/triton-ad-wheel` at `55b5dd7c3`](https://github.com/EnzymeAD/Enzyme-JAX/commit/55b5dd7c359d4f73dae290bbda960ba18dcc631d),
which pins Enzyme [`716ea82b7`](https://github.com/EnzymeAD/Enzyme/commit/716ea82b77f0c50e781ba0663666d555727670ce).
It builds `//:wheel` for the running Python and installs the wheel into
that same environment. The checkout is cached under `$XDG_CACHE_HOME/vtc`
(default `~/.cache/vtc`). Use `--source-dir PATH` to reuse a clean checkout
at the pinned commit. Pass extra Bazel flags after `--`, for example
`python scripts/install_enzyme.py -- --jobs=8`.

## Use with PyTorch

Decorate a functional Python launcher with `@vtc.torch.autograd(grid=..., vjp=..., jvp=...)`.
The launcher runs normally for the forward pass. Each derivative rule is a
`(kernel, bind_args)` pair. The binder receives the launcher inputs (including
scalar defaults), output scratch buffers, input derivative buffers, and output
derivative buffers as four tuples in PyTorch order. Return arguments in the order
expected by that rule's kernel. For example, a scalar kernel taking `(t_ptr, x_ptr)`
can use the same binder for both modes.

```python
@triton.jit
def square_kernel(t_ptr, x_ptr):
    x = tl.load(x_ptr)
    tl.store(t_ptr, x * x)


def square_args(inputs, outputs, dinputs, doutputs):
    return (vtc.Duplicated(outputs[0], doutputs[0]), vtc.Duplicated(inputs[0], dinputs[0]))


@vtc.torch.autograd(grid=(1,), vjp=(vtc.autodiff(square_kernel), square_args),
                    jvp=(vtc.fwddiff(square_kernel, tensor_shape=(1,)), square_args))
def square(x):
    t = torch.empty_like(x)
    square_kernel[(1,)](t, x)
    return t
```

In reverse mode PyTorch supplies the output seeds and VTC returns the accumulated
input gradients. VTC automatically tries to omit writes and full scratch buffers
for outputs paired directly with their seeds as above. If the derivative needs
a primal buffer, VTC retries with ordinary scratch. The wrapper borrows aligned,
disjoint, contiguous cotangents when the compiled pullback only reads them.
Otherwise it supplies private copies. On CUDA the compiler can store
directly into the wrapper's zeroed gradient buffers when it proves each
element has one writer, including for masked tiles. By default, raw `vtc.autodiff`
adds to existing gradients. For disjoint FP32 gradients with one writer
it can use an ordinary load, addition and store.
Keep binders pure and use outputs only
for metadata and argument binding. In forward mode PyTorch supplies the input tangents and VTC
returns the output tangents. Integer and scalar inputs have `None` derivative
slots. Use `vtc.Const` for inactive tensor pointers. The grid can be a tuple
or a callable accepting the launcher's arguments. Omit the JVP rule for
reverse-only training with `torch.compile(fullgraph=True)`.

Use contiguous, real, read-only tensor inputs on one device. Return a fresh
contiguous floating-point tensor or a tuple of such tensors, fully initialized
by the launcher. The rules describe
the whole decorated function. Put differentiable PyTorch preprocessing outside
it so PyTorch handles those operations. Pass changing kernel parameters as
launcher inputs so backward uses their forward-time values.

The [normalization example](examples/torch_normalize.py) differentiates
a loss through `x / x.sum()` and a linear layer. The [RMSNorm example](examples/rms_norm.py)
checks a VJP against PyTorch with two different seeds and a masked tail.
The [square example](examples/torch_square.py) shows a callable
grid, a VJP, and a JVP along `[1, 0, -1]`.

```sh
python examples/torch_square.py
```

```text
square(x) = [1.0, 4.0, 9.0]
x.grad = [2.0, 4.0, 6.0]
JVP = [2.0, 0.0, -6.0]
```

See the [autodiff API](docs/autodiff.rst) for raw Triton launches and argument
activity annotations. Run `python -m pytest tests` for the [small correctness
suite](tests/README.md). Larger workloads and artifact evaluation instructions
live in [vtc-bench](https://github.com/vimarsh6739/vtc-bench).
