# VTC benchmarks on NVIDIA H100

[Interactive dashboard](https://vtc-bench.modal-2150.chatgpt.site/) · [Latest speedups](https://vtc-bench.modal-2150.chatgpt.site/#speedups) · [Benchmark runs](https://github.com/EnzymeAD/vtc/actions/workflows/benchmarks.yml)

Open the downloaded `index.html` locally for the interactive charts. The figure uses
the median handwritten time divided by the median VTC time. Larger is faster for VTC.

![Selected kernel speedups on H100](speedups.png)

Each update records the compiler and benchmark commits in `state.json`.
The first measurement used the same H100 quick suite before CI activation.
See [the benchmark methodology](https://github.com/vimarsh6739/vtc-bench/tree/main/benchmarks/dashboard) for details.
