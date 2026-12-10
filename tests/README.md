# vtc correctness tests

Run `python -m pytest tests` from the vtc repository root with vtc, PyTorch,
pytest and a Triton-enabled Enzyme-JAX build installed. The six tutorial
workloads use CUDA. Each checks its primal and forward derivative against a
PyTorch reference and inspects the generated TTIR. Matmul and attention use a
fixed launch configuration so that vtc receives a Triton JIT function.

You can also run a workload directly or export its TTIR.

```bash
python tests/01-vector-add.py
python tests/01-vector-add.py --save-ttir /tmp/add.mlir
python tests/01-vector-add.py --save-ttir /tmp/add-primal.mlir --primal-only
```

All six scripts support these flags. The default export includes the primal
and its `fwddiffe...` derivative in a single verified module.
`--primal-and-derivative` selects this mode explicitly. The dropout workload
includes both its mask and seeded kernels. Primal-only export works without
Enzyme-JAX. Export specializes arguments on the active GPU and stops at TTIR
before launching the kernel. Use `--ttir-arch SM` to override the target CUDA
architecture.

The `mlir/` directory preserves the six original primal-only snapshots, with
seven entry functions. They were generated with CPU argument tensors and an
explicit SM90 target. To regenerate snapshots for the active GPU, run

```bash
for test in tests/0*.py; do
    python "$test" --save-ttir "tests/mlir/$(basename "${test%.py}").mlir" --primal-only
done
```

The snapshots omit source locations and can be used directly as TTIR inputs
to Enzyme-JAX. They contain no lit RUN lines or FileCheck assertions.
