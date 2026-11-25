# GPU time per complete speculative decode cycle

During a 512-token exact-copy answer, each HIP trace contained five complete repetitions of the same launch sequence. A cycle starts at draft top-k initialization and ends just before the next initialization. Each trace repeats the same kernel symbols, grid sizes and block sizes in the same order. The rows below match across builds after mapping the specialized RMSNorm and three-to-one gate fusion to their corresponding operations. The remaining launch signatures match exactly at each window. [Times and counts by kernel family for every cycle](results.json)

| Context | Enabled kernel | Launches per cycle | Weighted RMSNorm ms | State-space gate ms | All sampled kernels ms |
|---|---|---:|---:|---:|---:|
| 64K | weighted RMSNorm | 2,649 → 2,649 | 1.372 → 1.175 | 1.182 → 1.184 | 58.610 → 58.553 |
| 64K | gate | 2,649 → 2,553 | 1.379 → 1.385 | 1.183 → 0.400 | 58.565 → 58.285 |
| 128K | weighted RMSNorm | 2,649 → 2,649 | 1.389 → 1.167 | 1.190 → 1.194 | 65.610 → 65.361 |
| 128K | gate | 2,649 → 2,553 | 1.385 → 1.378 | 1.186 → 0.403 | 65.582 → 64.855 |

Each row shows its control followed by its candidate. Times are per-cycle means from one graph-disabled trace per configuration. They sum HIP launch durations and exclude host work, GPU idle intervals and graph execution. The trace boundaries omit partial cycles at either end. Use the normal server-generation measurements for output throughput. [RMSNorm server runs](../../weighted-rmsnorm/README.md) · [Gate experiment](../../softplus-gate/README.md)

The five-column cycle contains 48 state-space gates. Fusing each three-launch gate removes 96 launches from the cycle. All 141 specialized weighted RMSNorm calls retain one launch each. The standalone comparisons use their own control traces.

To reproduce a breakdown from the repository root, run the analyzer on a saved trace. It checks every complete cycle for identical launch signatures before pooling the measurements.

```sh
python3 outputs/gpu-profile/cycles.py outputs/softplus-gate/64-mode-2-events.txt.gz /tmp/gate-cycles.json
```
