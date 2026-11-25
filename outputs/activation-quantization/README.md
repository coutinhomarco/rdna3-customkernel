# Q8_1 activation quantization during answer generation

The two-value-per-lane gfx1100 kernel cut the weighted time of an isolated Q8_1 quantization from **3.408 to 3.194 µs (6.3%)** in HIP graph replay. Both activation bytes and the FP16 scale and sum matched the standard kernel in all fourteen shapes with both input seeds. The check included zeros, signed half-integer rounding boundaries, strided rows and padded inputs. All 74 target and draft projection operator cases also matched the control’s output hashes in both candidate processes. [Raw kernel results](runs.json) · [Results by shape](summary.json) · [Projection checks](projection-checks.json)

| Values per lane | Workgroup threads | Weighted µs per quantization |
|---:|---:|---:|
| Standard kernel | 256 | 3.408 |
| 1 | 128 | 3.256 |
| 2 | 128 | 3.194 |
| 4 | 128 | 3.250 |
| 4 | 64 | 3.237 |
| 4 | 256 | 3.242 |
| 8 | 64 | 3.384 |

The weights in this average are the four- and five-column shape frequencies from the [v3 generation trace](../gpu-profile/README.md). In that trace, Q8 activation quantization across all widths took 7.1% of sampled GPU time. The IQ4_XS decode candidate already uses its own activation layout on eligible calls. The paired server runs below measure the incremental change on v3.1.

Each variant has one subgroup compute the maximum absolute value of 32 activations. Each lane rounds its contiguous share to signed bytes and writes them to the original ggml block layout. The subgroup computes the integer sum before the FP16 conversion of scale and scaled sum. The selected kernel uses groups of 16 lanes. The dispatch covers contiguous innermost data with four or five columns and a complete unpadded feature row. [HIP patch](vector-q8.patch)

## Server results

| Window | v3.1 copy tok/s | Vector copy tok/s | v3.1 coding tok/s | Vector coding tok/s |
|---|---:|---:|---:|---:|
| 64K | 93.72 | 94.00 | 80.57 | 80.62 |
| 128K | 81.51 | 81.64 | 72.71 | 72.85 |

Each build had two sessions per window, three exact 512-token copies per session and four byte-identical coding answers. All sessions passed 290/290 coding cases. The control and candidate order was reversed at 128K. The small serving-rate differences leave the vector quantizer experimental. [Paired runs, answers and timings](serving-results.json)

## Reproduce

Apply the patch to the pinned HIP source and rebuild the backend, keeping a control runtime directory. The benchmark warms up a graph containing 64 quantization launches, then takes the median of 17 HIP event timings and divides by 64. The benchmark repeats the candidates in reverse order with a second activation seed. These timings measure repeated calls on the same device buffers. Build and run with absolute paths for the runtime directories and the published [compressed GPU trace](../gpu-profile/v3-events.txt.gz).

```sh
g++ -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include bench.cpp \
    -L"$CONTROL" -Wl,-rpath,"$CONTROL" -Wl,-rpath-link,"$CONTROL" -lggml-hip \
    -L/opt/rocm/lib -lamdhip64 -o /tmp/gfx1100-q8
python3 screen.py --out /tmp/gfx1100-q8-screen --control "$CONTROL" --candidate "$CANDIDATE" \
    --bench /tmp/gfx1100-q8 --profile "$V3_EVENT_TRACE"
```
