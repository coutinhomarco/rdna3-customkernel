# Weighted RMSNorm on gfx1100

The benchmark exercises the fused ggml RMSNorm and weight multiply for four or five 5,120-feature vectors. All five HIP variants keep the control’s 1,024 logical threads and wave32 summation order. The variants change the number of physical threads per workgroup and the number of workgroups writing a row. Each workgroup in a multi-slice configuration computes the complete row normalization factor before writing its own slice. The dispatch handles aligned FP32 input and broadcast feature weights. Overlapping input and output use one workgroup per row or the existing kernel. [Source patch relative to the combined build](weighted-rmsnorm.patch)

| Mode | Work assignment | Four vectors, operator / GPU µs | Five vectors, operator / GPU µs |
|---:|---|---:|---:|
| 0 | Control | 34.77 / 19.70 | 33.66 / 17.84 |
| 1 | 1,024 threads, one group/row | 33.55 / 17.80 | 32.77 / 17.04 |
| 2 | 512 threads, one group/row | 34.54 / 18.72 | 33.70 / 17.26 |
| 3 | 256 threads, one group/row | 36.53 / 20.76 | 33.93 / 18.12 |
| 4 | 256 threads, four output slices | 35.98 / 19.72 | 34.33 / 17.66 |
| 5 | 128 threads, eight output slices | 38.01 / 22.62 | 35.92 / 19.14 |

Only mode 1 lowered both the synchronized operator median and the separately sampled HIP event median at both widths. The trials used two random seeds, including zero inputs and differently scaled rows. Every output buffer matched its control byte for byte. A 4,096-feature case at each width verified fallback dispatch. Each process warmed each graph 24 times and took 101 measurements. [Individual output hashes, symbols, and per-process medians](operators.json) · [Aggregated medians](operator-summary.json)

## Reproduce

Apply the [combined build patch](../context-tuned/llama-gfx1100.patch) and then the [weighted RMSNorm patch](weighted-rmsnorm.patch) to llama.cpp `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Build for gfx1100 using the [HIP build configuration](../rdna3-decode-v2/README.md#reproduction). From this directory, supply the checkout and HIP library directory.

```sh
g++ -O3 -std=c++17 bench.cpp -I"$LLAMA/ggml/include" -L"$HIP_LIBDIR" -Wl,-rpath,"$HIP_LIBDIR" \
  -lggml-hip -lggml-base -o /tmp/rms-bench
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include observe.cpp \
  -L/opt/rocm/lib -lamdhip64 -ldl -o /tmp/rms-observe.so
python3 screen.py --bench /tmp/rms-bench --observer /tmp/rms-observe.so --runtime "$HIP_LIBDIR" --out /tmp/rms-results
```


## Server generation

Each window ran two control and two candidate sessions using the same HIP binary and a shared long-prompt state. The order was control, candidate, candidate, control at 64K and reversed at 128K. Each session generated three 512-token copies, four complete coding answers and four 48-position probability samples. Rates pool generated steps after the first token over server decode time. The exact-session count requires all four code answers to match the integrated release and every sampled top-five token distribution to match the control. [Per-session throughput](serving-summary.json) · [Generated answers, log probabilities and individual timings](serving-runs.json.gz)

| Window | Exact-copy tok/s, control → candidate | Coding tok/s, control → candidate | Exact sessions |
|---|---:|---:|---:|
| 64K | 94.95 → 95.49 | 83.19 → 83.69 | 4/4 |
| 128K | 82.64 → 82.73 | 72.36 → 72.47 | 4/4 |

The pooled generation gains were 0.57% for exact copy and 0.60% for coding at 64K, and 0.10% and 0.15% at 128K. There were two sessions per mode and workload, and both 128K effects were smaller than the span of at least one mode’s per-session rates. [Paired benchmark instructions](../context-tuned/README.md#reproduce)

Separate HIP event traces sampled 16,384 launches per configuration with graphs disabled. One observation covers all launches implementing the target operation. Means divide by the observed operation count for that configuration. [GPU timings](serving-profile.json)

| Window | Control / candidate observations | Mean GPU time per operation, µs |
|---|---:|---:|
| 64K | 871 / 871 | 9.80 → 8.40 |
| 128K | 872 / 872 | 9.91 → 8.34 |
