# Decode fusion comparisons on the RX 7900 XT

Three matched comparisons tested weighted RMSNorm, the fused state-space gate, and both together. At each window, each experiment used four separate server sessions on a common integrated-release prompt state. Each session ran four full coding tasks, three exact copies of 512 tokens and four 48-position top-five probability samples. Each row compares a candidate with control sessions from its own experiment. Controls use the integrated kernel paths. [Generation and probability benchmark](../context-tuned/README.md#reproduce)

| Window | Candidate | Coding tok/s, control → candidate | Exact-copy tok/s, control → candidate | Geometric mean gain |
|---|---|---:|---:|---:|
| 64K | rmsnorm | 83.19 → 83.69 | 94.95 → 95.49 | +0.59% |
| 64K | gate | 83.13 → 83.54 | 94.78 → 95.65 | +0.72% |
| 64K | both | 83.41 → 83.83 | 95.14 → 95.18 | +0.28% |
| 128K | rmsnorm | 72.36 → 72.47 | 82.64 → 82.73 | +0.12% |
| 128K | gate | 72.38 → 72.68 | 82.57 → 82.92 | +0.43% |
| 128K | both | 72.31 → 72.91 | 82.65 → 83.11 | +0.69% |

The selection ranks candidates by the geometric mean of their coding and exact-copy throughput ratios at that window. A candidate qualifies when both rates exceed its control and its code, scores, copy hashes, and sampled token distributions match. The two sessions per mode give limited precision for small differences. The per-session rates and quality checks are in the summary. [Results and selection](summary.json) · [Both fusions, complete sessions](combined-runs.json.gz) · [Weighted RMSNorm](../weighted-rmsnorm/README.md) · [Softplus gate](../softplus-gate/README.md)

To reproduce the combined run, apply both individual patches after the [integrated source patch](../context-tuned/llama-gfx1100.patch). Use the paired benchmark with `GGML_RDNA3_RMS_WAVE=1 GGML_RDNA3_SOFTPLUS_GATE=2` for the candidate and both flags set to zero for the control. The order was control, candidate, candidate, control at 64K and reversed at 128K.

The 64K gate-only configuration also completed a fresh 63,200-token prompt, a separate fresh thinking run and the held-out coding suite. Its 13 direct, eight thinking-enabled and four held-out answers all matched the released context-tuned build. It passed all 290 primary coding cases, 189 held-out cases, eight thinking-enabled structured tasks, and three exact copies. Set `GGML_RDNA3_RMS_WAVE=0 GGML_RDNA3_SOFTPLUS_GATE=2` on the [v2 launcher](../context-tuned-v2/README.md) to reproduce that configuration. [Full qualification](64-gate-qualification.json.gz)
