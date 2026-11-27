# RX 7900 XT kernels for llama.cpp

This repository contains the Vulkan prefill experiments and native HIP prefill and decode kernels for Qwen3.8-27B UD-IQ4_XS on an AMD Radeon RX 7900 XT. The source patches target llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Measurements use a Q4_K_M DFlash2 draft, Q5_0 keys and Q4_0 values.

The [Wave 8A `IQ3_S` LDS+panel, 57/64-layer mixed/uniform SwiGLU & Wave32 GDN scan build](outputs/wave8a-fusions/README.md) adds a 2 KB LDS `iq3s_grid` + 4-op branchless sign-negation `IQ3_S` kernel on coalesced `act_panel` (`-32%` isolated, `631 GB/s`), upgrades `IQ4_XS` SwiGLU to `b64+b128` (`673.5 GB/s = 89% HBM`) while extending split-wave fused SwiGLU to **57/64 FFN layers** (all mixed/uniform `IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`Q5_K`/`Q4_K` pairs, `0 spills`, `16 waves/SIMD`), and adds a full-Wave32 512B coalesced `float4` + non-temporal GDN decode scan (`-40.1%` isolated, `665 GB/s`). At **128K (`123,324` prompt tokens, `18.68 GiB` peak VRAM)**, strict 0-ULP `wave8a_exact` (`IQ3_PANEL + SWIGLU_EXT`, **9/9 identical 384-tok SHAs** across 10K/64K/128K) reaches **107.81 tok/s** exact copy (`+1.21%` vs Wave 7) and **76.70 tok/s** coding (`+1.13%`), while full Wave 8A (`+ GDN_SCAN`) reaches **108.41 tok/s** exact copy (`+1.77%` vs Wave 7, **2.16×** Stock HIP, **1.88×** Stock Vulkan, identical `306/306` SHA) and **77.91 tok/s** coding (`2.31×` Stock HIP). [Wave 8A patch](outputs/wave8a-fusions/wave8a-over-wave7.patch) · [Full Waves 1–8A patch](outputs/wave8a-fusions/wave1-8a-over-llm-hip-64.patch) · [Wave 8A JSON](outputs/wave8a-fusions/wave8a-results.json)

The [Wave 7 long-context decode attention & partial-tile prefill build](outputs/wave7-attention/README.md) eliminates `query` LDS (register-resident `Q` quarters waking all 16 waves in `Q×K^T`), adds a race-free 512-thread split mask scan, `exp2f` softmax, `span=4` transposed V loads, coalesced `float4` Q/epilogue transfers (`113 VGPRs`, `0 spills`, 3 WGs/WGP — cutting isolated decode attention by **-37% at 58K** and **-29% at 121K**), and extends `bulk_tile` prefill down to `nq >= 16` partial tails. At **128K (`123,324` prompt tokens, `18.67 GiB` peak VRAM)**, Wave 7 pushes decode to **106.83 tok/s** on exact copy (`+8.5%` vs Wave 6, `+19.0%` vs `shared-slots`, **2.13×** Stock HIP, **1.85×** Stock Vulkan, identical `306/306` SHA) and **76.04 tok/s** on coding (`+8.4%` vs Wave 6, **2.25×** Stock HIP, **1.71×** Stock Vulkan), while boosting partial-tail follow-up prefill by **+9.0–13.7%** (`362 → 412 tok/s`). Strict 0-ULP mode (`ATTN_V7=4`) adds **+1.9–2.2%** at 64K and **+3.1–3.7%** at 128K with 100% matching SHAs across all 6 workloads. [Wave 7 patch](outputs/wave7-attention/wave7-over-wave6.patch) · [Full Waves 1–7 patch](outputs/wave7-attention/wave1-7-over-llm-hip-64.patch) · [Wave 7 JSON](outputs/wave7-attention/wave7-results.json)

The [Wave 6 quantized MatVec & inline `Q8KPanel32` build](outputs/wave6-matvec/README.md) builds on Waves 1–5 with decode-once `Q4_K`/`Q5_K`/`Q6_K`/`IQ3_S`/`IQ3_XXS` kernels (16-byte `b128` header loads, full-rate `__mul24` & FP32 FMAs), a wave32-coalesced `Q8KPanel32` activation layout emitted inline across all 5 upstream producers (0 standalone pack launches, pushing the `Q5_K` LM head to **705.5 GB/s = 93.2%** of the shader ceiling and `Q4_K` by **-18% to -20%**), and software-pipelined `IQ4_XS` `down_proj` prefetch. In counterbalanced HIP-graph trials against `llm-hip-64`, decode reached **89.57 → 101.06 tok/s (+12.83%)** on 10K cold copy, **83.89 → 94.67 tok/s (+12.86%)** on 10K cached copy, **71.30 → 80.62 tok/s (+13.09%)** on 10K coding, and **67.92 → 74.72 tok/s (+10.01%)** on 54K coding (+3.5–4.4% over Wave 5) — 100% bit-exact (`128/128` tokens, `max|Δlogprob| = 0.000000`, matching SHA-256). Against **pure stock upstream `llama.cpp` (`e6d624b9a`, zero custom kernels)** at 10K / 54K / 123K (`-c 131072 -ub 256`, `18.92 GiB` peak VRAM), Wave 6 reaches **+23.1% / +64.5% / +57.8–65.1%** coding decode (**+36.3% / +52.6% / +88.5%** prefill; **+70.6%** 123K exact copy at **98.25 tok/s**) over stock Vulkan, and **+29.9% / +53.1% / +92.9–107.6%** coding decode (**+2.0% / +16.5% / +44.5%** prefill; **+95.6%** 123K exact copy) over stock HIP — while beating the prior `shared-slots` best by **+9.5–10.9%** at 123K (100% bit-exact). [Full stock-to-Wave-6 tables (10K / 54K / 128K)](outputs/wave6-matvec/README.md#cumulative-gain-from-pure-stock-upstream-llamacpp-e6d624b9a-zero-custom-kernels) · [Wave 6 patch](outputs/wave6-matvec/wave6-over-wave5.patch) · [Full Waves 1–6 patch](outputs/wave6-matvec/wave1-6-over-llm-hip-64.patch) · [Wave 6 benchmark JSON](outputs/wave6-matvec/wave6-results.json) · [Stock vs Wave 6 JSON](outputs/wave6-matvec/stock-vs-wave6-results.json) · [128K JSON](outputs/wave6-matvec/bench-128k-results.json)

The [Waves 1–5 decode fusion & activation-cache build](outputs/wave1-5-fusions/README.md) adds graph-wide HIP-Graph-safe `Q8_1`/`IQ4_panel` activation caching, fused `Add+RMSNorm+Quant`, `GDN alpha/beta`, `GDN output norm+SiLU+Quant`, direct-read GDN recurrent state (eliminating 144 MB/step of HBM copy), 4-in-1 GDN conv-state super-fusion, wave32 `Q5_0`/`Q4_0` KV quantization, `QK RMSNorm+mRoPE+FWHT<256>`, `Attn-Out FWHT<64>+strided gate+Quant`, and extended `rowwave` coverage. In counterbalanced HIP-graph trials against `llm-hip-64`, decode improved from **89.58 → 97.04 tok/s (+8.33%)** on cold copy, **84.09 → 90.96 tok/s (+8.17%)** on cached copy, **71.35 → 77.31 tok/s (+8.35%)** on 10K coding, and **67.85 → 72.09 tok/s (+6.25%)** on 54K coding — bit-exact (`128/128` tokens, `max|Δlogprob| = 0.000000`, matching SHA-256). [Incremental & full patches](outputs/wave1-5-fusions/wave1-5-over-llm-hip-64.patch) · [Wave 5 benchmark JSON](outputs/wave1-5-fusions/wave5-results.json) · [Wave 5 GPU profile](outputs/wave1-5-fusions/README.md#steady-state-decode-gpu-profile-wave-5)

The [vLLM comparison](outputs/vllm-octave/README.md#serving-results) loaded the same Q4 DFlash2 drafter with target Octave KV on this 20 GB card. At 64K, vLLM reached 189.05 prompt and 9.31 coding tok/s. Both vLLM and stock Vulkan passed the 479 coding cases. [Interactive 64K HIP launcher for omp-local](outputs/rollback-slots/README.md#interactive-64k-coding-with-omp-local)

The [shared rollback-index build](outputs/rollback-slots/README.md) removes 141 GPU launches per speculative cycle on this card. Against the combined build in alternating sessions, coding generation improved from 86.69 to 87.21 tok/s at 64K and from 76.05 to 76.71 tok/s at 128K. Cold input throughput was 0.35–0.53% lower in one pair at each window. [Fresh prompt comparison](outputs/rollback-slots/prefill-summary.json) · [Installation](outputs/rollback-slots/README.md#installation) · [Matched serving measurements](outputs/rollback-slots/serving-summary.json)

The [combined attention and convolution build](outputs/conv-concat/README.md) reached **764.4 prompt, 87.17 coding and 99.92 exact-copy tok/s at 64K**, and **600.9 prompt, 77.02 coding and 88.06 exact-copy tok/s at 128K** on the 253 W profile. Both windows passed 290 primary coding cases, 189 held-out cases and all eight thinking-enabled structured questions. [Installation](outputs/conv-concat/README.md#run-both-kernels) · [Fresh serving measurements](outputs/conv-concat/combined-summary.json) · [Counterbalanced generation trials](outputs/conv-concat/serving-summary.json)

The [long-context attention build](outputs/long-context-attention/README.md) processed 63,200 fresh tokens at 764.4 tok/s and 128,000 at 601.2 tok/s on the 253 W profile. The contemporaneous v2 controls reached 743.2 and 572.0 tok/s. Both windows passed the same primary, held-out, copy and thinking-enabled checks. [Fresh prompt and generation results](outputs/long-context-attention/summary.json) · [Profile by prompt depth](outputs/gpu-profile/prompt-depth/README.md)

| Context window | Fresh input, original Vulkan → combined HIP | Coding output, Vulkan → HIP | Exact-copy output, Vulkan → HIP |
|---|---:|---:|---:|
| 64K | 448.5 → 724.4 tok/s | 59.89 → 83.37 tok/s | 71.07 → 95.63 tok/s |
| 128K | 303.2 → 559.4 tok/s | 44.79 → 72.21 tok/s | 51.18 → 83.23 tok/s |

The combined build processed the same 63,200- and 128,000-token projects from scratch. At each window it passed 290 primary coding cases, 189 held-out coding cases, all three exact copies and all eight thinking-enabled structured tasks. Direct structured answers with thinking disabled scored 1/8 and 2/8. Generation on the eight thinking-enabled tasks averaged 74.62 and 63.66 tok/s, including reasoning tokens. [Raw serving and quality measurements](outputs/context-tuned/README.md) · [Generation GPU profile](outputs/gpu-profile/context-tuned/README.md)

The [context-tuned v2 package](outputs/context-tuned-v2/README.md) also passed the full 64K and 128K answer suite. Its weighted RMSNorm and state-space gate changed 128K coding throughput from 72.31 to 72.91 tok/s and exact copying from 82.65 to 83.11 tok/s in matched sessions. [Independent and combined fusion comparisons](outputs/decode-fusions/README.md)

## Run the tested HIP build

On the original RX 7900 XT workstation, extract the packaged HIP runtime and invoke its launcher. It uses the installed fast-128 model profile, ROCm and jemalloc. The model weights are supplied separately.

```sh
cd outputs
sha256sum -c rdna3-context-tuned.sha256
mkdir -p /tmp/rdna-context-runtime
tar --zstd -xf rdna3-context-tuned.tar.zst -C /tmp/rdna-context-runtime
/tmp/rdna-context-runtime/rdna3-context-tuned/fast-128 --ctx-size 131072
```

Use `65536` for the 64K window. [Combined source and reproduction](outputs/context-tuned/README.md#reproduce) · [v3.1 results and package](outputs/rdna3-decode-v3.1/README.md) · [Original fast-128 profile](outputs/fast-128-results.md)

The [v3.2 decode-only option](outputs/rdna3-decode-v3.2/qualification.md) keeps the original 256-token prompt processing path and combines the exact feed-forward and activation-packing kernels.

## Further kernel experiments

A specialized weighted RMSNorm passed the matched generation checks and reduced its kernel time at both windows. In full serving the coding gain was 0.60% at 64K and 0.15% at 128K. A separate kernel fuses the Qwen state-space gate into one launch. [Weighted RMSNorm serving results](outputs/weighted-rmsnorm/README.md#server-generation) · [Softplus gate experiment](outputs/softplus-gate/README.md)

The two kernels also run together in an opt-in build. In the fresh 64K and 128K direct runs, all 13 answers at each window matched the released build. The combined kernels removed 96 launches from each measured speculative decode cycle. [Combined candidate and runtime](outputs/context-tuned-v2/README.md) · [Matched GPU time per cycle](outputs/gpu-profile/cycles/README.md)

Five alternative wave assignments for IQ4_XS projections returned identical output. The integrated kernel had the lowest aggregate operator time at both four and five columns. [IQ4_XS column scheduling](outputs/iq4-columns/README.md) · [Offline gfx1100 reduction prototypes](outputs/iq4-columns/reduction/README.md)

Multi-row HIP weight projections improved end-to-end generation at both window sizes. [Projection experiments](outputs/weight-projections/README.md)

Eight packed IQ4_XS weight kernels were tested on six model tensors. The fastest reduced their combined operator time by 1.95%. A separate HIP kernel for the DFlash2 vocabulary selector reduced its five-row top-16 operation from 119.2 to 67.5 µs. The 64K and 128K serving tests found no meaningful improvement in answer speed. HIP v3 retains the v2 vocabulary selector. [Weight layouts](outputs/iq4-layout/README.md) · [Vocabulary selection](outputs/draft-selection/README.md)

The [HIP GPU profile](outputs/gpu-profile/README.md) breaks the 64K generation trace down by kernel family and weight format. [Adaptive draft width](outputs/draft-width/README.md) improved exact-copy throughput by 10.7–11.8% across the two windows, with smaller and mixed effects on coding speed.

With thinking enabled, both v2 and v3 passed all eight structured-answer tasks at each context size. [Matched answer-quality evaluation](outputs/answer-quality/README.md)

[Fused HIP prompt attention](outputs/hip-prefill/README.md) reached 629.8 input tok/s at 64K and 488.7 at 128K. Its 64K reasoning and 128K coding regressions keep it experimental. The subsequent 32-key tiled kernel reached 720.4 and 584.8 input tok/s on the 63,200- and 128,000-token prompts with a 512-token microbatch. At 128K, reducing its microbatch to 256 reached 553.9 input tok/s and recovered all 290 coding cases, including four missed at 512. At 512 it passed all eight reasoning questions with thinking enabled at both windows. [Tiled input results and likelihood checks](outputs/hip-prefill/README.md#tiled-attention-at-64k-and-128k) · [IQ4_XS activation packing in v3.1](outputs/iq4-activations/README.md)

[Feed-forward gate and up fusion](outputs/ffn-swiglu/README.md) combines both IQ4_XS projections and SwiGLU in one native RDNA3 kernel after packing the input. It cut isolated operator time by 10.7–11.0% with bit-identical outputs.

[Decode attention wave scheduling](outputs/decode-attention/staging/README.md) tests four ways to stage the long key/value cache during answer generation. The released kernel was faster on the 64K and 128K workloads.

[Cooperative attention merge](outputs/decode-attention/merge/README.md) reduces full five-query attention time from 500 to 480 µs at 64K and from 956 to 912 µs at 128K. It preserves the order of the FP32 sums.

[Native wave32 reductions](outputs/weight-projections/wave-reduce/README.md) cover the quantized weight projections and fused IQ4_XS SwiGLU on gfx1100. The real-weight projection screen covers 74 model, width and shape combinations.

[Power, memory clock and undervolting experiments](outputs/hardware-tuning/README.md) compare fresh prompt and generation throughput, GPU energy per token and answer quality on the actual card.
