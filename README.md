# vtc

vtc differentiates Triton kernels at the MLIR level with Enzyme. It exposes
`vtc.fwddiff(kernel)` for forward mode and `vtc.autodiff(kernel)` for combined
reverse mode. Both take the same launch grid as the original Triton kernel.
Code using the Triton fork can change
`from triton.experimental import Const, Duplicated, autodiff, fwddiff` to
`from vtc import Const, Duplicated, autodiff, fwddiff`.

## Install

VTC requires the exact Triton-enabled `enzyme-ad` build pinned in
[`pyproject.toml`](pyproject.toml). With the matching wheel for your
Python version and platform, run this command from the VTC checkout.

```sh
python -m pip install --find-links /path/to/wheels -e .
```

Use `-e '.[torch]'` to include PyTorch or `-e '.[test]'` for PyTorch and pytest.

### Build the compiler from Git

Enzyme-JAX builds its wheel with Bazel. The staging branch has no pip
build backend. To reproduce the pinned wheel, check out
[`vim/triton-ad-wheel` at `c8a41701c`](https://github.com/EnzymeAD/Enzyme-JAX/commit/c8a41701ce2fc172d83c8363538f56a6fe2812f4),
which pins Enzyme [`33b9b8214`](https://github.com/EnzymeAD/Enzyme/commit/33b9b821473a7dfc44d51552a91063f24c1ded8d).
With the [build prerequisites](https://github.com/EnzymeAD/Enzyme-JAX/blob/c8a41701ce2fc172d83c8363538f56a6fe2812f4/README.md#building-from-source)
installed, run from the VTC checkout.

```sh
git clone --branch vim/triton-ad-wheel https://github.com/EnzymeAD/Enzyme-JAX.git ../Enzyme-JAX-triton-ad
git -C ../Enzyme-JAX-triton-ad checkout --detach c8a41701ce2fc172d83c8363538f56a6fe2812f4
py_version=$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
(cd ../Enzyme-JAX-triton-ad && bazel build --repo_env=HERMETIC_PYTHON_VERSION="$py_version" //:wheel)
python -m pip install --find-links ../Enzyme-JAX-triton-ad/bazel-bin -e .
```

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
input gradients. In forward mode PyTorch supplies the input tangents and VTC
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
`x / x.sum()`. The [square example](examples/torch_square.py) shows a callable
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
