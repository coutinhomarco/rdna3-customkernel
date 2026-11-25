# Combined weighted RMSNorm and state-space gate on the RX 7900 XT

This HIP build adds the weighted RMSNorm kernel and fused softplus gate to the earlier context-tuned runtime. Both specializations run in four- and five-column decode. The launcher uses a 512-token prompt microbatch at 64K and 256 at 128K. The table gives one fresh direct request at each window, four coding completions, three 512-token exact copies, and a separate fresh thinking run with eight structured questions. Generation pools timed steps after the first token across answers of the same kind. [Numerical summary](summary.json) · [Input speed by prompt position](prompt-depth/README.md) · [All answers, scores, timings and package hashes](qualification.json.gz)

| Window | Fresh input tokens | Input tok/s | Coding tok/s | Exact-copy tok/s | Thinking tok/s |
|---|---:|---:|---:|---:|---:|
| 64K | 63,200 | 720.6 | 83.92 | 96.06 | 75.02 |
| 128K | 128,000 | 555.1 | 72.72 | 83.33 | 64.03 |

At each window, all 13 direct answers matched the earlier context-tuned release. The code passed 290/290 primary test cases and 189/189 held-out test cases. The incident handoff and all three exact copies passed. The eight thinking-enabled answers matched the release and passed all eight structured checks. With thinking disabled, the structured scores were 1/8 at 64K and 2/8 at 128K.

The matched decode experiment restored one common prompt state per window and used the same binary with both fusions switched on or off. Compared with its contemporaneous controls, enabling both changed coding and exact-copy throughput by +0.51% and +0.04% at 64K, and by +0.82% and +0.55% at 128K. Each mode had two server sessions per window. [Paired results and per-run rates](../decode-fusions/README.md) · [Measured GPU contributions](../gpu-profile/cycles/README.md)

## Run on the benchmark workstation

From the repository root, extract the archive. The launcher uses the locally installed fast-128 target and draft models, ROCm, and jemalloc. [Runtime archive](../rdna3-context-tuned-v2.tar.zst) · [Archive checksum](../rdna3-context-tuned-v2.sha256)

```sh
(cd outputs && sha256sum -c rdna3-context-tuned-v2.sha256)
mkdir -p /tmp/rdna-context-v2
tar --zstd -xf outputs/rdna3-context-tuned-v2.tar.zst -C /tmp/rdna-context-v2
/tmp/rdna-context-v2/rdna3-context-tuned-v2/fast-128 --ctx-size 131072
```

Use `65536` for the smaller window. To use the earlier decode paths, set `GGML_RDNA3_RMS_WAVE=0 GGML_RDNA3_SOFTPLUS_GATE=0`. The [cumulative source patch](llama-gfx1100.patch) applies to llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Use the [gfx1100 build flags](../rdna3-decode-v2/README.md#reproduction) and the [long-context benchmark](../context-tuned/README.md#reproduce) with this launcher to repeat the measurements.
