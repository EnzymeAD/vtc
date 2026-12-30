# VTC benchmarks on NVIDIA H100

[Public dashboard](https://enzymead.github.io/vtc/benchmarks/) · [Speedups](https://enzymead.github.io/vtc/benchmarks/#speedups) · [PNG](https://enzymead.github.io/vtc/benchmarks/speedups.png) · [JSON](https://enzymead.github.io/vtc/benchmarks/state.json) · [Actions runs](https://github.com/EnzymeAD/vtc/actions/workflows/benchmarks.yml)

[EnzymeAD/vtc](https://github.com/EnzymeAD/vtc) main pushes measure the
latest [vtc-bench](https://github.com/vimarsh6739/vtc-bench) quick suite.
Each measurement records both Git commits. The figure divides median
handwritten time by median VTC time. Ratios above 1× favor VTC.

![Selected kernel speedups on H100](speedups.png)

GitHub Pages serves only `docs/`. The root `index.html` is an offline copy
with additional run details. The initial H100 run predates CI activation.
See the [benchmark methodology](https://github.com/vimarsh6739/vtc-bench/tree/main/benchmarks/dashboard).
