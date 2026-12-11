# vtc

vtc differentiates Triton kernels at the MLIR level with Enzyme. It exposes
`vtc.fwddiff(kernel)` for forward mode and `vtc.autodiff(kernel)` for combined
reverse mode. Both take the same launch grid as the original Triton kernel.
Code using the Triton fork can change
`from triton.experimental import Const, Duplicated, autodiff, fwddiff` to
`from vtc import Const, Duplicated, autodiff, fwddiff`.

## Install

Install a Triton-enabled Enzyme-JAX wheel built for your Python environment,
then install vtc from this checkout. The `torch` extra installs PyTorch.
The `test` extra includes both PyTorch and pytest.

```sh
python -m pip install /path/to/enzyme_ad-*.whl
python -m pip install -e '.[test]'
```

## Use with PyTorch

The [normalization example](examples/torch_normalize.py) uses
`@vtc.torch.autograd(jvp=True)` to differentiate `x / x.sum()` with
`backward()`, `torch.func.vjp`, and `torch.func.jvp`. Omit `jvp=True` for
reverse-only training with `torch.compile(fullgraph=True)`.

Write an ordinary Python launcher that calls `kernel[grid](...)` directly
and returns its fresh contiguous output buffer. vtc inspects the launcher's
source at decoration time and matches the returned tensor to a kernel argument
at call time. The kernel must fully initialize the output and treat its input
tensors as read-only. PyTorch differentiates input preparation such as `x.contiguous()`.

The [square example](examples/torch_square.py) defines a Triton kernel that
loads each element, squares it, and stores the result. The
`@vtc.torch.autograd(jvp=True)` decorator supplies the backward and forward-mode
rules for the `square` launcher. The example computes the gradient of the sum
of squares and the JVP along `[1, 0, -1]`.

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
