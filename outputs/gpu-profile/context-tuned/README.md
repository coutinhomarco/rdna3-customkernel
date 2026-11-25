# GPU time during generation with the combined HIP build

Each capture samples 16,384 HIP kernel launches while the server generates a 512-token copy. The server first restored its own freshly computed project prefix at the indicated context length. Timing events were recorded in the issuing HIP stream with graph capture disabled. A normal, uninstrumented run supplied the separately reported end-to-end throughput. Percentages use the sum of recorded kernel durations within each sample. [Normal serving](../../context-tuned/README.md) · [64K events](64-events.txt.gz) · [128K events](128-events.txt.gz) · [Summarizer](../summarize.py)

| Kernel family | 64K GPU ms (% of sample) | 128K GPU ms (% of sample) |
|---|---:|---:|
| Quantized weight matvec | 171.18 (47.0%) | 171.52 (42.3%) |
| Native attention | 40.34 (11.1%) | 78.95 (19.5%) |
| Fused IQ4_XS gate, up and SwiGLU | 31.32 (8.6%) | 31.13 (7.7%) |
| Row gathers, scatters, copies and concatenation | 24.97 (6.8%) | 24.95 (6.2%) |
| Q8 activation quantization | 24.26 (6.7%) | 24.09 (5.9%) |
| RMSNorm | 18.75 (5.1%) | 18.80 (4.6%) |
| Elementwise binary operations | 16.60 (4.6%) | 16.59 (4.1%) |
| Activations and scaling | 12.29 (3.4%) | 12.29 (3.0%) |
| Other kernels | 10.70 (2.9%) | 10.69 (2.6%) |
| Gated delta and state-space convolution | 8.90 (2.4%) | 8.90 (2.2%) |
| Native attention merge | 2.42 (0.7%) | 4.75 (1.2%) |
| Other attention | 1.84 (0.5%) | 1.81 (0.4%) |
| Draft top-k | 0.94 (0.3%) | 0.95 (0.2%) |
| Total | 364.51 (100%) | 405.42 (100%) |

A second analysis compares matched, complete speculative decode cycles across the integrated and experimental kernels. [GPU time per decode cycle](../cycles/README.md)

## Weight formats

The following entries break down the standalone quantized weight matvec family in the table above. The fused IQ4_XS gate/up/SwiGLU kernel has its own family because its recorded duration includes the activation operation. Activation packing is timed separately. [Per-symbol totals at 64K](64.json) · [Per-symbol totals at 128K](128.json)

| Weight format | 64K GPU ms (% of sample) | 128K GPU ms (% of sample) |
|---|---:|---:|
| IQ4_XS | 57.50 (15.8%) | 57.24 (14.1%) |
| Q5_K | 33.11 (9.1%) | 33.70 (8.3%) |
| Q4_K | 31.20 (8.6%) | 31.08 (7.7%) |
| IQ3_S | 20.27 (5.6%) | 20.20 (5.0%) |
| IQ3_XXS | 10.39 (2.9%) | 10.41 (2.6%) |
| Q8_0 | 8.35 (2.3%) | 8.34 (2.1%) |
| IQ2_S | 3.37 (0.9%) | 3.52 (0.9%) |
| Q6_K | 2.25 (0.6%) | 2.26 (0.6%) |
| Q3_K | 2.24 (0.6%) | 2.17 (0.5%) |
| IQ2_XS | 1.27 (0.3%) | 1.43 (0.4%) |
| IQ4_NL | 0.75 (0.2%) | 0.68 (0.2%) |
| Q2_K | 0.49 (0.1%) | 0.49 (0.1%) |

## Collect a serving trace

Build the HIP event collector, then restore the checkpoint produced by the [direct benchmark](../../context-tuned/README.md#reproduce). The profile phase warms the model with one copy, enables the event collector for a second copy, and writes one trace file. Use a fresh output directory per trace. The collector samples kernel durations on the issuing HIP stream. Profiling disables HIP graph execution.

```sh
g++ -O2 -fPIC -shared -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include outputs/gpu-profile/events.cpp \
  -L/opt/rocm/lib -lamdhip64 -ldl -o /tmp/rdna-events.so
python3 outputs/context-tuned/benchmark.py --launcher outputs/context-tuned/fast-128 --window 64 \
  --phase profile --state /tmp/rdna-context-results/64-direct.bin --profile-library /tmp/rdna-events.so \
  --out /tmp/rdna-profile
python3 outputs/gpu-profile/summarize.py /tmp/rdna-profile/64-profile-events.txt /tmp/rdna-profile/summary.json
```
