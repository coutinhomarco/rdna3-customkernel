# Phase 0: Early Experiments (Archive — Qwen3.8-27B)

> **Historical archive:** Covers the initial Phase 0 Vulkan → native HIP groundwork on `Qwen3.8-27B` before Waves 1–17. For the complete multi-model progression (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Inkling-2-Mini`) through Wave 17, see [OPTIMIZATION_HISTORY.md](OPTIMIZATION_HISTORY.md) and the [top-level README](../README.md).

The early work started from a stock llama.cpp **Vulkan** setup and produced the HIP backend,
the decode-attention kernel, the first MatVec/fusion kernels and a long list of screens — many of which were
**rejected**. This page summarises that phase; every item links to its own write-up with raw data and patches.

> **Comparability warning.** Phase 0 measured a synthetic 63,200-token (64K window) and 128,000-token (128K window)
> project, with 512-token exact-copy replies and four coding tasks restored from a saved prefix. The waves later used
> different prompts (≈ 54K/64K and 123K tokens). Compare *within* a table, not across the two phases.
> All runs: Qwen3.8-27B `UD-IQ4_XS`, DFlash2 `Q4_K_M` draft, `n_max = 4`, K=q5_0/V=q4_0, RX 7900 XT, greedy.

## 1. Starting point: Vulkan `fast-128`

| Result | Detail | Write-up |
|---|---|---|
| Session save/restore for 128K coding | A 129,926-token slot snapshot is 2.96 GiB and saves in ≈ 0.83 s, so revisiting a repository skips the multi-minute prefill. Operator profile of Vulkan identified where custom work would pay off. | [fast-128-results.md](../outputs/vulkan-fast-128/fast-128-results.md) |
| Vulkan flash-attention patch for gfx1100 | Fresh 131,040-token request: **248.6 s vs 436.8 s** to first visible token (input 300 → 529 tok/s). Passed 290/290 hidden code checks; kept opt-in because a reasoning question exhausted its thinking budget. | [vulkan-fast-128](../outputs/vulkan-fast-128/README.md) |

## 2. Native HIP decode: v1 → v3.2

The first HIP build replaced decode attention with a hand-written wave32 WMMA kernel and then added projections and fusions.
Generation tok/s on the 64K / 128K project (identical-answer copy · coding), all passing 290/290 hidden coding cases:

| Build | 64K copy | 64K coding | 128K copy | 128K coding | What changed |
|---|---:|---:|---:|---:|---|
| Installed Vulkan | 71.07 | 59.89 | 51.18 | 44.79 | baseline |
| HIP control (stock HIP, no custom kernels) | 65.81 | 57.28 | 47.43 | 41.30 | — |
| **v1** | 75.90 | 65.50 | 59.55 | 53.24 | native wave32 decode attention ([rdna3-decode](../outputs/rdna3-decode/README.md)) |
| **v2** | 89.56 | 76.37 | 78.09 | 69.45 | improved attention kernel ([rdna3-decode-v2](../outputs/rdna3-decode-v2/README.md)) |
| **v3** | 92.71 | 79.46 | 80.62 | 71.78 | HIP weight-projection kernels, e.g. Q5_K LM head 2.13→1.60 ms ([rdna3-decode-v3](../outputs/rdna3-decode-v3/README.md), [weight-projections](../outputs/weight-projections/README.md)) |
| **v3.1** | 93.72 | 80.57 | 81.51 | 72.71 | packed IQ4_XS activation panel (+1.1–2.3 % operator) ([v3.1](../outputs/rdna3-decode-v3.1/README.md)) |
| **v3.2** | — | — | — | — | fused IQ4_XS gate/up + SwiGLU (−10.7…−11.0 % operator) and shared packed activations ([v3.2](../outputs/rdna3-decode-v3.2/README.md)) |
| Combined (context-tuned + attention + concat), 253 W | 99.92 | 87.17 | 88.06 | 77.02 | all of the above plus long-context attention, conv-concat, RMSNorm and gate fusions ([context-tuned](../outputs/context-tuned/README.md)) |
| + shared rollback slots | — | 87.21 | — | 76.71 | one rollback index per cycle ([rollback-slots](../outputs/rollback-slots/README.md)) |

Cold prompt processing over the same period: 64K **448.5 → 764.4 tok/s**, 128K **303.2 → 600.9 tok/s** on the 253 W
profile ([long-context-attention](../outputs/long-context-attention/README.md), [gpu-profile](../outputs/gpu-profile/README.md)).

## 3. What each Phase 0 experiment found

### Adopted

| Experiment | Result | Link |
|---|---|---|
| Tiled HIP prompt attention | First fused version: 64K input 560→630 tok/s (+12.4 %), 128K 404→489 tok/s, but it missed 4/290 coding cases at 128K. The follow-up 32-key tiled kernel reached 720 / 585 tok/s (64K / 128K, `-ub 512`) and, at `-ub 256`, 554 tok/s at 128K while recovering all 290 cases | [hip-prefill](../outputs/hip-prefill/README.md) |
| Long-context prompt + decode attention | Pair-packed Q4_0 dequant, per-wave mask check, 16 query components moved to LDS (removes 9 VGPR spills); 128K graph 21.80→19.16 ms | [long-context-attention](../outputs/long-context-attention/README.md) |
| Cooperative ordered split-attention merge | 5-query attention 500→480 µs @64K, 956→912 µs @128K; FP32 sum order preserved | [decode-attention/merge](../outputs/decode-attention/merge/README.md) |
| Wave32 softmax (native permutes + DPP, padded score rows, register state) | 128K 5-query: 0.855→0.788 ms | [decode-attention/softmax](../outputs/decode-attention/softmax/README.md) |
| Weight projections (4 rows/wave for LM head, 2 for small) | Q5_K vocabulary projection 2.127→1.603 ms | [weight-projections](../outputs/weight-projections/README.md) |
| IQ4_XS activation panel | 5 columns: 449.3→438.8 µs summed (−2.3 %) | [iq4-activations](../outputs/iq4-activations/README.md) |
| Fused IQ4_XS gate+up+SwiGLU | 182.3→162.2 µs (−11 %), 85 VGPRs, 0 spills | [ffn-swiglu](../outputs/ffn-swiglu/README.md) |
| Shared activation between adjacent projections | −1.5 to −7.7 % on real pairs | [projection-reuse](../outputs/projection-reuse/README.md) |
| Shared rollback indices | 144 → 3 index-building launches per cycle, 1.07 → 0.02 ms | [rollback-slots](../outputs/rollback-slots/README.md) |
| Weighted RMSNorm, fused softplus gate, conv concat | Operator-level up to −60 % (softplus gate), ≈ −3 % (RMSNorm); end-to-end +0.1…+0.7 % each | [weighted-rmsnorm](../outputs/weighted-rmsnorm/README.md), [softplus-gate](../outputs/softplus-gate/README.md), [conv-concat](../outputs/conv-concat/README.md), [decode-fusions](../outputs/decode-fusions/README.md) |
| Adaptive draft width (4 → 7 after 8 clean rounds) | **Exact copy +11.8 % @64K / +10.7 % @128K**; coding −1.8…+0.5 %. Optional; 4-token profile stays default | [draft-width](../outputs/draft-width/README.md) |
| Hardware tuning (LACT) | 253 W + 1,275–1,300 MHz memory + −50 mV is the efficiency sweet spot; 282 W adds +3–4 % for −6 % tokens/J | [hardware-tuning](../outputs/hardware-tuning/README.md) |

### Tried and rejected (negative results)

| Experiment | What happened | Link |
|---|---|---|
| Staging K/V tiles separately, unpack V during QK, prefetch next K | 5-query attention **+10.3 % @64K, +12.1 % @128K slower** | [decode-attention/staging](../outputs/decode-attention/staging/README.md) |
| Softmax directly from WMMA score fragments | 0.958 ms vs 0.806 ms control — keep score work distributed across waves | [decode-attention/fragment-score](../outputs/decode-attention/fragment-score/README.md) |
| Q8_1 activation quantizer, 2 values/lane | −6.3 % on a 3.4 µs kernel; serving differences ≤ 0.2 %, left experimental | [activation-quantization](../outputs/activation-quantization/README.md) |
| IQ4_XS packed weight layouts (8 modes, 6 tensors) | best −1.95 % operator, no end-to-end gain | [iq4-layout](../outputs/iq4-layout/README.md) |
| Splitting IQ4_XS columns across waves (5 modes) | all **slower** than one-wave-per-row (+1 % to +74 %) | [iq4-columns](../outputs/iq4-columns/README.md) |
| DPP / interleaved lane reductions | prototypes evaluated offline; native wave32 reductions kept | [iq4-columns/reduction](../outputs/iq4-columns/reduction/) |
| Staging activations in shared memory for LM head | 2.54–3.12 ms vs 1.6 ms (slower) | [weight-projections](../outputs/weight-projections/README.md) |
| MMQ tile-size overrides for prompt IQ4_XS | stock tile selection was fastest at 256/512 tokens | [prompt-matmul](../outputs/prompt-matmul/README.md) |
| Tile-pruning top-16 vocabulary selector | 119→67.5 µs operator (−43 %) but **no** end-to-end change | [draft-selection](../outputs/draft-selection/README.md) |
| Always using 7 draft tokens | missed 4/290 coding cases at 64K; replaced by the adaptive scheme | [draft-width](../outputs/draft-width/README.md) |
| vLLM + Octave KV | 189 prompt / 9.3 coding tok/s at 64K on 20 GB — far behind llama.cpp HIP | [vllm-octave](../outputs/vllm-octave/README.md) |

## 4. Quality gates used in this phase

Phase 0 introduced the evaluation suite that the waves later replaced with SHA comparisons: **290 hidden coding cases**
(1,600-token budget), **189 held-out coding cases**, **8 structured-answer questions** with thinking enabled (2,048
tokens) and the midnight-handoff reasoning question, plus byte-for-byte comparison of 512-token copies and
pre-sampling logprobs. Details: [answer-quality](../outputs/answer-quality/README.md).

## 5. Lessons that carried into the waves

1. Attention was the first bottleneck (decode attention kernel: v1→v2 alone was +18 % at 64K, +31 % at 128K);
   after that, quantized MatVecs dominated and Waves 1–9 attacked them.
2. Per-operator microbenchmarks can look excellent (−43 % top-16 selector, −6 % Q8 quantizer) and still not move
   end-to-end speed — always confirm with a serving run.
3. Keep FP32 summation order identical to get byte-exact outputs; that discipline made every later A/B trivial to verify.
4. Launch count matters: shared rollback slots and fused small kernels each bought ≤ 1 % alone, but compounded
   into the Wave 1–5 graph-wide fusion work.
