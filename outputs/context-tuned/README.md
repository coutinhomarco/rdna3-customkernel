# Combined HIP kernels on the Radeon RX 7900 XT

The build uses tiled prompt attention, shared activation packing, fused feed-forward projections with SwiGLU, and cooperative attention reduction during generation. The launcher selects a 512-token prompt microbatch at a 65,536-token window and 256 tokens at a 131,072-token window. In a previous 128K experiment a 512-token microbatch missed four after-midnight cases in the generated reader function. [Microbatch experiment](../hip-prefill/README.md#tiled-attention-at-64k-and-128k)

The table compares the original Vulkan fast-128 measurements with the combined HIP build. Both processed the same project prompts with zero cached tokens. Each HIP window had one fresh direct request. The four coding answers and three 512-token copies used the prefix produced by that request. Rates pool generation steps after the first token over server decode time. The Vulkan measurements were taken earlier on the same workstation. [Original Vulkan serving measurements](../vulkan-fast-128/README.md) · [Original prompt throughput](../rdna3-decode-v2/README.md) · [Combined results](summary.json)

| Window | Fresh input tokens | Input tok/s, Vulkan → HIP | Coding tok/s, Vulkan → HIP | Exact copy tok/s, Vulkan → HIP |
|---|---:|---:|---:|---:|
| 64K | 63,200 | 448.5 → 724.4 | 59.89 → 83.37 | 71.07 → 95.63 |
| 128K | 128,000 | 303.2 → 559.4 | 44.79 → 72.21 | 51.18 → 83.23 |

## Answer quality

| Window | Coding cases | Direct structured answers | Thinking-enabled structured answers | Held-out coding cases | Exact copies | Incident handoff |
|---|---:|---:|---:|---:|---:|---:|
| 64K | 290/290 | 1/8 | Pending | Pending | 3/3 | 1/1 |
| 128K | 290/290 | 2/8 | Pending | Pending | 3/3 | 1/1 |

Direct and thinking-enabled requests each compute their own fresh prompt. The held-out code tasks restore the corresponding direct run’s saved state. All 13 direct answers at each window matched the standalone tiled-attention control at that window’s microbatch. The structured-answer suite scores the final JSON against the fixture. [Raw responses, timings, runtime hashes and test verdicts](qualification.json.gz)

## Reproduce

Apply the cumulative patch to llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`, build the HIP backend for gfx1100 and place the server and shared libraries under `runtime/` beside the launcher. The launcher uses the original workstation’s installed fast-128 profile, ROCm and jemalloc. The benchmark requires the project fixtures in this repository. [Cumulative patch](llama-gfx1100.patch) · [HIP build configuration](../rdna3-decode-v2/README.md#reproduction)

```sh
for window in 64 128; do
  for phase in direct thinking holdout; do
    python3 outputs/context-tuned/benchmark.py --launcher outputs/context-tuned/fast-128 \
      --window "$window" --phase "$phase" --out /tmp/rdna-context-results
  done
done
```
