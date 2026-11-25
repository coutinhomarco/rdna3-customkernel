# GPU time per complete speculative decode cycle

During a 512-token exact-copy answer, each HIP trace contained five complete repetitions of the same launch sequence. A cycle starts at draft top-k initialization and ends just before the next initialization. Each trace repeats the same kernel symbols, grid sizes and block sizes in the same order. The rows below match across builds after mapping the specialized RMSNorm and three-to-one gate fusion to their corresponding operations. The remaining launch signatures match exactly at each window. [Times and counts by kernel family for every cycle](results.json)

| Context | Enabled kernel | Launches per cycle | Weighted RMSNorm ms | State-space gate ms | All sampled kernels ms |
|---|---|---:|---:|---:|---:|
| 64K | weighted RMSNorm | 2,649 → 2,649 | 1.372 → 1.175 | 1.182 → 1.184 | 58.610 → 58.553 |
| 64K | gate | 2,649 → 2,553 | 1.379 → 1.385 | 1.183 → 0.400 | 58.565 → 58.285 |
| 64K | both | 2,649 → 2,553 | 1.372 → 1.176 | 1.195 → 0.398 | 58.916 → 57.655 |
| 128K | weighted RMSNorm | 2,649 → 2,649 | 1.389 → 1.167 | 1.190 → 1.194 | 65.610 → 65.361 |
| 128K | gate | 2,649 → 2,553 | 1.385 → 1.378 | 1.186 → 0.403 | 65.582 → 64.855 |
| 128K | both | 2,649 → 2,553 | 1.386 → 1.177 | 1.197 → 0.399 | 65.666 → 64.552 |

Each row shows its control followed by its candidate. Times are per-cycle means from one graph-disabled trace per configuration. They sum HIP launch durations and exclude host work, GPU idle intervals and graph execution. The trace boundaries omit partial cycles at either end. Use the normal server-generation measurements for output throughput. [RMSNorm server runs](../../weighted-rmsnorm/README.md) · [Gate experiment](../../softplus-gate/README.md)

The five-column cycle contains 48 state-space gates. Fusing each three-launch gate removes 96 launches from the cycle. All 141 specialized weighted RMSNorm calls retain one launch each. The standalone comparisons use their own control traces. The combined comparison uses the previously measured integrated release at the same window. [64K combined trace](64-both-events.txt.gz) · [128K combined trace](128-both-events.txt.gz)

The compiled IQ4_XS code and the large Q5_K projection were also checked against the RDNA 3 design. [Instruction scheduling and bandwidth hypotheses](../rdna3-isa/README.md)

## Contribution with both kernels enabled

Each row gives the mean GPU time per cycle and the share of all recorded kernel time.

| Kernel family | 64K ms (% of cycle) | 128K ms (% of cycle) |
|---|---:|---:|
| Quantized weight matvec | 27.52 (47.7%) | 27.65 (42.8%) |
| Native attention | 6.43 (11.1%) | 12.69 (19.7%) |
| Fused IQ4_XS gate, up and SwiGLU | 5.17 (9.0%) | 5.21 (8.1%) |
| Row gathers, scatters, copies and concatenation | 4.01 (6.9%) | 4.02 (6.2%) |
| Q8 activation quantization | 3.87 (6.7%) | 3.87 (6.0%) |
| Elementwise binary operations | 1.89 (3.3%) | 1.90 (2.9%) |
| Other kernels | 1.73 (3.0%) | 1.74 (2.7%) |
| RMSNorm | 1.63 (2.8%) | 1.64 (2.5%) |
| Activations and scaling | 1.55 (2.7%) | 1.56 (2.4%) |
| Gated delta and state-space convolution | 1.43 (2.5%) | 1.44 (2.2%) |
| Specialized weighted RMSNorm | 1.18 (2.0%) | 1.18 (1.8%) |
| State-space softplus gate | 0.40 (0.7%) | 0.40 (0.6%) |
| Native attention merge | 0.39 (0.7%) | 0.80 (1.2%) |
| Other attention | 0.30 (0.5%) | 0.31 (0.5%) |
| Draft top-k | 0.16 (0.3%) | 0.16 (0.2%) |
| Total | 57.66 (100%) | 64.55 (100%) |


To reproduce a breakdown from the repository root, run the analyzer on a saved trace. It checks every complete cycle for identical launch signatures before pooling the measurements.

```sh
python3 outputs/gpu-profile/cycles.py outputs/softplus-gate/64-mode-2-events.txt.gz /tmp/gate-cycles.json
```
