# Experiment index (`outputs/`)

Every folder contains a README with method, raw measurements and (usually) the patch against upstream llama.cpp
`e6d624b9a`. **The patches in older folders are historical and are all superseded by**
[`patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch`](../patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch).
Old prebuilt `*.tar.zst` runtimes (`rdna3-decode-v*`, `context-tuned*`, `draft-width-runtime`) and `libggml-vulkan.so.1`
were removed from the working tree (-194 MB); **build from the patches** instead (they are still in git history if needed).

> Experiments before Wave 1 are summarised, with what was adopted vs rejected, in [docs/EARLY_EXPERIMENTS.md](../docs/EARLY_EXPERIMENTS.md).

## Current line (Waves 1–9)

| Folder | Topic |
|---|---|
| [wave1-5-fusions](wave1-5-fusions/README.md) | Activation cache and decode fusions |
| [wave6-matvec](wave6-matvec/README.md) | Decode-once quantized MatVecs, inline Q8KPanel32; stock-vs-Wave-6 tables |
| [wave7-attention](wave7-attention/README.md) | Zero-LDS 16-wave decode attention, partial-tile prefill |
| [wave8a-fusions](wave8a-fusions/README.md) | IQ3_S LDS+panel, SwiGLU for 57/64 layers, GDN scan |
| [wave8b-fusions](wave8b-fusions/README.md) | Mixed SwiGLU, `dot_v8`, NT attention loads (Waves 1–9 best) |
| [wave9-wide-draft](wave9-wide-draft/README.md) | `cols = 7 \| 8` kernels and the case for `n_max = 4` |
| [wave10-vskip-vocabtrim](wave10-vskip-vocabtrim/README.md) | Zero-V-load tile skipping (`ATTN_V7=6/7`), DFlash2 `VocabTrim`, anchor skip, `ngram-mod` hybrid, PR #33373 |
| [inkling2-mini](inkling2-mini/README.md) | Inkling-2-Mini (`inkling2_loop` + `dspark`) port, Waves 1–9 over upstream `441d04598` (+17.7% copy) |
| [qwen4-35b-a3b](qwen4-35b-a3b/README.md) | Qwen4-35B-A3B (`qwen4exp`) port, Waves 1–6 over upstream `59b7165` (+17.9% tg64, 101.6 t/s 32K MTP) |

## Decode attention & prefill

| Folder | Topic |
|---|---|
| [rdna3-decode](rdna3-decode/README.md) → [v2](rdna3-decode-v2/README.md) → [v3](rdna3-decode-v3/README.md) → [v3.1](rdna3-decode-v3.1/README.md) → [v3.2](rdna3-decode-v3.2/README.md) | First native wave32 decode kernels and their iterations |
| [decode-attention](decode-attention/) | Staging, softmax, fragment-score and ordered-merge experiments (patches + data) |
| [long-context-attention](long-context-attention/README.md) | Long-context attention (63K/128K prompt processing) |
| [hip-prefill](hip-prefill/README.md) | Fused / tiled prompt attention variants |
| [prompt-matmul](prompt-matmul/README.md) | IQ4_XS matmul during prompt processing |
| [vulkan-fast-128](vulkan-fast-128/README.md) | Vulkan flash-attention patch for RX 7900 XT (the original baseline) |

## Weight projections, quantization & fusions

| Folder | Topic |
|---|---|
| [iq4-layout](iq4-layout/README.md), [iq4-columns](iq4-columns/README.md), [iq4-activations](iq4-activations/README.md) | IQ4_XS weight layouts, wave assignments, activation panel |
| [activation-quantization](activation-quantization/README.md), [projection-reuse](projection-reuse/README.md), [weight-projections](weight-projections/README.md) | Q8_1 activations, shared inputs, multi-row projections |
| [ffn-swiglu](ffn-swiglu/README.md) | First fused IQ4_XS gate+up+SwiGLU |
| [weighted-rmsnorm](weighted-rmsnorm/README.md), [softplus-gate](softplus-gate/README.md), [decode-fusions](decode-fusions/README.md), [conv-concat](conv-concat/README.md) | Small fusions for the GDN layers |
| [rollback-slots](rollback-slots/README.md) | Shared speculative rollback index (−141 launches/cycle) |

## Speculative decoding

| Folder | Topic |
|---|---|
| [draft-width](draft-width/README.md) | Adaptive DFlash2 draft width |
| [draft-selection](draft-selection/README.md) | Vocabulary top-16 selector kernels |

## Evaluation, profiling & hardware

| Folder | Topic |
|---|---|
| [answer-quality](answer-quality/README.md) | Coding / held-out / thinking answer suites at 64K and 128K |
| [gpu-profile](gpu-profile/README.md) | Event-trace tooling and per-version kernel breakdowns |
| [runtime-speculative-optimization](runtime-speculative-optimization/README.md) | Graph-enabled cycle profiling (Exp A), `--backend-sampling` (Exp B-lite), Grouped NVFP4 MoE (Exp E), Piecewise Graphs (Exp F), [external research matrix](runtime-speculative-optimization/external-research-matrix.md), and [rejected experiments](runtime-speculative-optimization/rejected-experiments.md) |
| [hardware-tuning](hardware-tuning/README.md) | Power cap, memory clock, undervolt vs speed and tokens/joule |
| [vllm-octave](vllm-octave/README.md) | vLLM comparison |
| [context-tuned](context-tuned/README.md), [context-tuned-v2](context-tuned-v2/README.md) | Early combined builds and serving measurements |
| [wave11-vram-speculative](wave11-vram-speculative/README.md) | Wave 11 (Qwen4-35B-A3B & Qwen3.8): shared target/draft scratch arena (`e7c36fa`), `mmproj-Q8_0` GPU vision, MTP `nmax=2`, HIP prefill profiling & `Q8_0 -> rocBLAS` (`5691209`, +9.0%–24.5% prefill), and rejected screens |
| [wave12-qwen4-ple-fusions](wave12-qwen4-ple-fusions/README.md) | Wave 12–13 (Qwen4-35B-A3B): PLE physical RAM residency (`--lazy-mode off`), populated 57K/120K CPU+GPU profiles, `GGML_RDNA3_FUSE_MMVQ_SCALE` & `GGML_RDNA3_FUSE_SHGATE`, rejected `ROCBLAS_F32_OUT`, DFlash2 & INT4/INT8 WMMA audits, roofline convergence |
| [wave14-v2-framework](wave14-v2-framework/README.md) | Wave 14: modular v2.0 optimizer framework, 5-op zero-carry HIP `IQ2_S`/`IQ3_S` sign negation, batched `Q6_K`/`Q8_0` MMVQ, DFlash2 `VocabTrim=98304`, opt-in `--ngram`, 5 Hz live telemetry |
| [wave15-spec-latency-reduction](wave15-spec-latency-reduction/README.md) | Wave 15 (Phases 0–4): unprofiled 7-phase trace, staged pinned H2D + in-graph D2D scatter, 2-slot draft `cgraph` cache, 2-stage GPU greedy argmax, 32-slot LRU graph pool (`0` eager), 8 bit-exact RDNA3 fusions (`-403` launches/cyc, `16.81→14.01 ms/step`, `143.61 t/s` coding / `163.35 t/s` core avg / `141.82 t/s` @ 63K) |
| [wave16-kernel-fusion-dispatch-reduction](wave16-kernel-fusion-dispatch-reduction/README.md) | Wave 16 (Phases 4A–4F) + Qwen4 DFlash2 `attn_mix.cur` tap & GGUF v2 (`causal=true`, `layers+1`) fix: Draft Q8/tail, GDN MMQ-Q8/conv-prep, MoE Q8/ShExp, 80× HC Pre-MLP DPP `Q6_K`, QSA prep + HIP-graph-safe radix-select Top-K mask, KV-pad `512` + `OUTPUT` key hash + yield skip (`-872` launches/cyc `2,056→1,184`, `12.27 ms/step`, `d=0` `244.15 t/s` avg / `290.0 t/s` reasoning, `63.3K` `183.16 t/s`, `120K` `166.81 t/s`, `0` rebuilds, `0 B` spill) |
| [wave17-ws1-ws4-fusions](wave17-ws1-ws4-fusions/README.md) | Wave 17 (WS-1 → WS-4): zero-VRAM batched HIP checkpoint copy (`322→0` sync D2H, `-122 ms` req1), opt-in `MAPPED_H2D=0`, fused `dflash2` `conv_k2+add+norm+q8` (`-18`), 256-WG atomic last-block MoE Router+TopK (`-40`), deferred `moe_weighted_reduction` folded into `shgate+hc_post+norm` (`-39`), QSA `keep`-fill defer + `K` `rope+fwht256+set_rows_q5_0` + `V` `fwht64+set_rows_q4_0` (`-30`), plus rejected `fattn-vec` short & cooperative `HC_DOWN_UP` GWS barrier audit (`-127` launches/cyc `1,185→1,058`, **`11.87 ms/step`**, `d=0` **`254.45 t/s`** avg / **`294.85 t/s`** reasoning, `63.3K` **`187.49 t/s`** / `3,019 t/s` pp, `120K` **`171.10 t/s`** / `80 MiB` GTT, 0-ULP bit-exact, `0 B` spill) |

> Several scripts in these folders contain absolute paths from the author's workstation
> (`/home/marco/...`). Treat them as templates and adjust model/binary paths.
