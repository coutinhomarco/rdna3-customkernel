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
| 64K | 290/290 | 1/8 | 8/8 | 189/189 | 3/3 | 1/1 |
| 128K | 290/290 | 2/8 | 8/8 | 189/189 | 3/3 | 1/1 |

Direct and thinking-enabled requests each compute their own fresh prompt. The held-out code tasks restore the corresponding direct run’s saved state. All 13 direct answers at each window matched the standalone tiled-attention control at that window’s microbatch. The structured-answer suite scores the final JSON against the fixture. [Raw responses, timings, runtime hashes and test verdicts](qualification.json.gz)

The integrated and v3.1 runtimes were also compared on continuous WikiText-2 passages at the two released microbatches. [Full-vocabulary likelihood and top-token agreement](likelihood/README.md)

## Thinking-enabled generation

Counts include internal reasoning and the final answer reported by the server across all eight structured tasks. Generation throughput pools the timed steps after the first token of each response.

| Window | Fresh thinking prompt tokens | Input tok/s | Generated tokens | Generation tok/s |
|---|---:|---:|---:|---:|
| 64K | 63,240 | 721.2 | 5,908 | 74.62 |
| 128K | 128,040 | 554.2 | 5,967 | 63.66 |

## Run the tested build

The packaged launcher and shared libraries match the files used for the fresh prompt and answer checks. On the original workstation, extract the archive in a separate directory. [Runtime archive](../rdna3-context-tuned.tar.zst) · [SHA-256](../rdna3-context-tuned.sha256) · [Generation GPU profile](../gpu-profile/context-tuned/README.md)

```sh
cd outputs
sha256sum -c rdna3-context-tuned.sha256
mkdir -p /tmp/rdna-context-runtime
tar --zstd -xf rdna3-context-tuned.tar.zst -C /tmp/rdna-context-runtime
/tmp/rdna-context-runtime/rdna3-context-tuned/fast-128 --ctx-size 131072
```

For the 64K profile, pass `--ctx-size 65536`.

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

To compare decode kernels on identical input, first run the direct phase once to create the saved state, then use one output directory per server run. The paired phase restores that state, grades four code completions, checks three 512-token copies and records the top five token log probabilities at 48 positions per coding task. For example, these commands compare the two modes of the weighted RMSNorm experiment on a binary built with that patch.

```sh
for run in 1 2 3 4; do
  case "$run" in 1|4) mode=0 ;; *) mode=1 ;; esac
  GGML_RDNA3_RMS_WAVE="$mode" python3 outputs/context-tuned/benchmark.py \
    --launcher "$EXPERIMENT_LAUNCHER" --window 64 --phase paired \
    --state /tmp/rdna-context-results/64-direct.bin --out "/tmp/rdna-rms-run-$run"
done
```
