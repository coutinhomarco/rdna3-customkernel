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
