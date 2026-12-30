---
name: use-vtc
description: Install or diagnose EnzymeAD VTC, differentiate a Triton kernel, or replace a handwritten PyTorch backward with VTC. Use for VTC gradient checks, VJPs, JVPs and raw reverse launches.
---

# Use VTC

Work in the caller's project. Identify the target launcher and the project's
Python interpreter, VTC pin and test command. Preserve the public signature,
forward behavior, grid and tuning. Start with one operator and keep the old
backward available as a reference until the comparison passes.

## Get a working environment

Look for a supplied VTC bundle or checkout. When this skill is linked,
resolve its real path and look two directories above the skill folder.
The commands below run from the bundle or checkout root with the target
interpreter. Keep the bundle path separate from the project path.

- **Already installed** — check the versions and run `python scripts/check.py`
  if available. Reuse a working installation that matches the project.
- **Wheel bundle** — read its README for the Python, platform and CUDA stack.
  Verify `sha256sum -c SHA256SUMS` and run
  `python -m pip install --no-index --find-links . -r requirements.txt`
  in a compatible environment with the other dependencies present. Use
  `uv pip install --python /path/to/python` with the same options for uv.
- **Source** — read the checkout's README and pyproject.toml. Prefer a
  matching compiler wheel. With CUDA PyTorch already installed, run
  `python -m pip install --find-links /path/to/wheels -e .`.
  If a source build is needed, check the prerequisites and use the pinned
  `scripts/install_enzyme.py` in that checkout. Never substitute a generic
  enzyme-ad build or change the project's Torch/Triton pins to force a fit.

If neither is available and VTC is missing, use the project's specified
revision of EnzymeAD/vtc if accessible. Otherwise request the matching bundle
or repository access. Avoid guessing a package from its short name.

Run `python scripts/check.py` after setup. If unavailable, inspect the installed
VTC requirements and run the project's numerical check below. If CUDA is
unavailable, report the environment result and leave a runnable GPU test.
An import alone cannot verify differentiation. If a first Triton launch
fails loading the kernel binary, compare the driver and `TRITON_PTXAS_PATH`
with the release's tested setup. Retry with a compatible assembler scoped
to that command before editing the operator.

## Choose the integration

**PyTorch training** — start with a VJP on a functional launcher. Follow
`examples/torch_square.py` in the bundle or checkout. For a kernel with
argument order `(x, out, n, BLOCK)`, the rule looks like this:

```python
def bind(inputs, outputs, dinputs, doutputs):
    x, = inputs
    return (vtc.Duplicated(x, dinputs[0]),
            vtc.Duplicated(outputs[0], doutputs[0]), x.numel(), BLOCK)

@vtc.torch.autograd(grid=grid, vjp=(vtc.autodiff(kernel), bind))
def op(x):
    out = torch.empty_like(x)
    kernel[grid(x)](x, out, x.numel(), BLOCK=BLOCK)
    return out
```

The grid callable takes launcher arguments. The binder gets four tuples in
launcher order, including scalar defaults, and returns **kernel** order.
Keep it pure. Outputs are scratch, so use them only for metadata and binding.
Use contiguous, real, read-only inputs on one device and fresh, fully written,
contiguous floating outputs. Put differentiable preprocessing outside the
decorator. The rule must cover the whole launcher. For multiple kernels,
first identify the intermediate derivatives. One kernel's rule may cover
only part of the function. Add `jvp=(vtc.fwddiff(kernel), bind)` for forward
AD if the same binding is valid.

**Direct Triton launches** — use `vtc.fwddiff(kernel)[grid]` for tangents
or `vtc.autodiff(kernel)[grid]` for combined reverse. Pair active pointers
with `vtc.Duplicated` and mark inactive pointers with `vtc.Const`. Raw
reverse adds to input gradients. Zero them for each independent launch.
Restore output seeds too, since ordinary stores consume them.
On versions with `zeroed_grad_args`, this is a promise about the
buffers you already cleared. Omit it for accumulation. VTC automatically
checks whether reverse mode can reload immutable inputs from disjoint
CUDA storage. Views sharing an allocation keep their saved tiles.
For a write-only output without a required primal, use
`vtc.DuplicatedNoNeed.from_seed(seed)` to preserve a CUDA tensor seed.
VTC borrows it when safe and otherwise makes a private copy. A sum
updated only with relaxed floating-point `tl.atomic_add` also qualifies
when all returned old values are unused. Keep `Duplicated` for ordered
updates, readbacks or a required primal result. For tensor
descriptors, pass raw pointers to reverse mode and build descriptors in
the Triton body with `tl.make_tensor_descriptor` before any loop. Check
`docs/autodiff.rst` at the installed revision before reusing forward outputs,
omitting buffers or changing numerical options.

With `fast_math=True`, two gradient dots can share a rounded FP16 or BF16
seed, including for masked and scaled products. Check the errors for each
input against FP32 and use `fast_math=False` to disable that rounding.
With the same opt-in, reverse mode can share monomials in FP32 and
FP64 projections into `DuplicatedNoNeed` outputs. For narrow storage,
extend inputs before forming powers and round at each final store.
Check the
gradients with independent seeds on each output and representative
input scales. Keep fast math disabled when regrouping products or sums
could put intermediate values out of range.

Use `vtc.stop_gradient(x)` inside the kernel when only one use of `x`
is passive. For a write-only forward output prefer `saved_output_args`.
For an equivalent, available intermediate use `vtc.saved_value(expr, saved)`
in reverse. Both operands must have the same floating dtype and shape.
Keep `expr` as the differentiable primal and check the supplied value
on a fresh call. The derivative follows only `expr`. See
`examples/saved_value.py`.

For an FP16 or BF16 read-only CUDA input, pass an FP32 PyTorch gradient
in `vtc.Duplicated(x, dx)` to accumulate contributions across programs.
Use matching shape and element strides, a 16-byte aligned destination,
disjoint storage and the default reverse pipeline. Keep output seeds and
JVP tangents in their primal dtype. Check both fresh and accumulated
gradients as in `examples/gradient_precision.py`.

For autotuning, pass `@triton.autotune` directly over `@triton.jit`
to `autodiff` or `fwddiff`. VTC tunes the derivative independently
using private PyTorch derivative buffers. Keep Triton's reset and
restore settings for mutated primals. A manual tuning loop must also
restore gradients and seeds before each trial. See `examples/autotune.py`.

## Verify the requested operator

Compare outputs and each requested derivative to the original or a PyTorch
reference with the same inputs. Use a nonuniform upstream gradient, then
a zero one to catch stale contributions. Include a size with a masked tail
when applicable. See `examples/rms_norm.py` for a complete comparison.
Use project tolerances and report the exact reproducer,
versions, devices and any untested paths. If results disagree, reduce to
one fixed launch before attributing the problem to the compiler.
