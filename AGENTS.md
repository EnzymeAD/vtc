# Working on VTC

For installation or help differentiating a kernel in another project, start
with [Use VTC](skills/use-vtc/SKILL.md). When editing this checkout, use an
editable install and check that `python -c "import vtc; print(vtc.__file__)"`
from **outside** the repo resolves here. A wheel or another checkout can
otherwise make a test look green.

- Read [the API contract](docs/autodiff.rst) for raw launches in
  `vtc/_autodiff.py` and the `autograd` docstring for `vtc/torch.py`.
- Reproduce a reported kernel failure with a small fixed launch and a numerical
  reference. Preserve the failing shape, dtype, seed and launch parameters.
- Run `python -m pytest -q tests/test_autodiff.py` for raw launches or
  `python -m pytest -q tests/test_torch.py` for the wrapper. Run
  `python -m pytest -q -rs tests` for changes across both. Report CUDA skips.
- When changing a launch contract, test its effect over two calls and update
  the relevant example, docs and skill. Keep compiler versions in
  `pyproject.toml` consistent with `scripts/install_enzyme.py`.
