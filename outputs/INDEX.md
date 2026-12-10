# Experiment Index (`outputs/`)

Each folder contains a write-up (`README.md`), raw benchmark JSONs/traces, and incremental patches or verification tools. Scripts inside `outputs/*/tools/` may reference workstation paths and should be treated as templates.

> Historical Qwen3.8-27B patches in `wave1-5` through `wave10` are superseded by the consolidated patch [`patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch`](../patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch). Pre-wave Phase 0 experiments are summarized in [docs/EARLY_EXPERIMENTS.md](../docs/EARLY_EXPERIMENTS.md).

---

## 1. Qwen4-35B-A3B (`Waves 11–26`, Flagship)

| Folder | Scope & Headline Result |
|---|---|
| [**wave26-prefill-wmma-own-dispatch**](wave26-prefill-wmma-own-dispatch/README.md) | **Wave 26 (Latest, `#94` + `#95`, `3878a89d5`):** `BT=64` chunked BF16 WMMA GDN, dense `MMB` (`Q4_K`/`Q5_K`/`IQ4_XS` only), FA anti-spill `q_lds`, plus direct HSA AQL `OwnDispatch` + `GGML_RDNA3_KACQ()` (`3.57%` keeps acquire @ 63K, `0-ULP` parity @ `8K`/`63K`, COv4 Tensile `kernarg` & SDMA/event fence fixes). **`238.7 t/s` (`11.76 ms/step`, `REAL-12`), `279.1 t/s` (`120K`), `3,093–3,120 pp` (`63K`), `86.1–94.1 MiB` GTT (`0` spill).** |
| [wave25-dflash2-v5-upstream-merge](wave25-dflash2-v5-upstream-merge/README.md) | **Wave 25:** On-policy `DFlash2-Q6_K-v5-gsq` (`18/18` best, `+16.6%` tool-call, `+13.4%` long-ctx, `+7.1%` PT-BR) + `vocab_remap_98304_v5.bin` (`31.6×` PT-BR OOV drop) + `AK T=1.2`, plus 196-commit `upstream/master` (`758aae5ae`) merge (`1c6df2aff`: `-530 MiB` VRAM, `70.1 MiB` GTT, `+2.5–3.0%` prefill, Wave 20A GDN > upstream prologue). **`289.6 t/s` (`120K`, `7.01×`), `275.8 t/s` (`63.3K`), `268.0 t/s` (`Agent-12`), `243.8 t/s` (`REAL-12`).** |
| [wave21-24-gsq-rco-iq3s](wave21-24-gsq-rco-iq3s/README.md) | **Waves 21–24:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`) custom RDNA3 kernels (`0dd6fc8a8`): `Q8_0` HC up-pre fusion (`600/600`), `K=512` MoE `down` `hw16`, `BF16` zero-LDS MMVF, `IQ1_M` fused MMQ + `FUSE_MMQ_GLU` for `IQ2_{S,XS,XXS}`, `unpack_ksigns_u8`/`ggml_hip_iq_negate4_nibble`, LDS-only `mmq_syncthreads_lds` (`0` `buffer_gl0_inv`), and paired `k01 += 8` `ds_load_b64` (`107–128 VGPR`, `0 B` spill). **`263.0 t/s` (`64K`), `281.4 t/s` (`120K`, `+10.3%` vs `UD`, `-2.19 GiB` VRAM), `283.2 t/s` (`256K + GPU Vision` in `19.99 GiB`).** |
| [wave20-kernel-squeeze-adaptive-k](wave20-kernel-squeeze-adaptive-k/README.md) | **Wave 20:** 0-ULP NT-load GDN replay scan (`-222 µs`), `BF16` `MMVF`, `B <= 6` wide verify (`WS-20B`), confidence-gated `Adaptive-K ∈ {2..5}` + lazy multi-`B` pool (`WS-20C`), zero-VRAM frequency-remapped `VocabTrim=98304` LUT (`WS-20D`), 5-slot `Draft-OPD` v4 (`WS-20E`), GPU top-K readback (`#26`), and prefill recovery + PLE `posix_fadvise` (`#61`/`#86`). **`293.4 / 279.3 / 272.3 t/s` (`0K / 63.3K / 120K`), `244.5 t/s` held-out agent.** |
| [wave19-dflash2-posttraining](wave19-dflash2-posttraining/README.md) | **Wave 19:** Closing the acceptance-length gap via zero-copy `ngram-mod,draft-dflash2` chaining + `needs_prompt()` fix (`a590ec4b1`), exact PyTorch `DFlash2` (`100.00%` top-1 / `0.999999` cos parity vs `llama.cpp`), native C++ `UD-IQ3_S` harvester (`4.89M` prefill / `726K` sup tokens), and single-GPU ROCm on-policy post-training (`wd=0.0`, sparse-safe L2-SP, on-policy chain masking, `Q6_K-v3`). **`234.8 t/s` (`+16.7`, peak `242.0`) @ `120K`, `248.0 t/s` @ `63.3K`, `221.2 t/s` (`+16.3`, `10/12` wins) on unseen coding-agent replay, `216.5` `0K` coding / `196.9` `0K` PT-BR.** |
| [wave18-qsa-long-context](wave18-qsa-long-context/README.md) | **Wave 18:** Eliminated the QSA long-context knee (`d=0 → 120K`): indirect NT `Q5_0` `lightning_indexer` (`95 VGPR`, `-167…-277 MiB` VRAM), persistent device kpool + `32 B` analytic range mask (`t_target_inp` `265→10 µs` O(1)), multi-WG atomic last-block compact Top-K (`1,130→331 µs`), and RDNA3 indirect-`kv_rows` GQA=8 `Q5_0/Q4_0` sparse FA (`84 VGPR`, `3,190→468 µs`, `2.86e-8` vs FP64). **`257.4 / 245.4 / 218.1 t/s` (`0K / 63.3K / 120K`, `+30.9%` @ 63K, `+27.5%` @ 120K), `300.0 t/s` reasoning, `11.85 / 12.26 / 12.47 ms/step`, `0 B` spill.** |
| [wave17-ws1-ws4-fusions](wave17-ws1-ws4-fusions/README.md) | **Wave 17:** Zero-VRAM batched HIP checkpoints (`322→0` D2H, `-122 ms`), opt-in `MAPPED_H2D=0`, fused draft `conv_k2+add+norm+q8` (`-18`), 256-WG atomic last-block MoE Router+TopK (`-40`, `-291 µs`), deferred `moe_red+shgate` (`-39`), QSA `keep`-fill + `K`/`V` RoPE/FWHT+`set_rows` (`-30`), plus rejected `fattn-vec` short & cooperative `HC_DOWN_UP` audit. `1,058` ops/cyc, `11.87 ms/step`, `254.5 / 187.5 / 171.1 t/s` (`0K / 63.3K / 120K`), `294.9 t/s` reasoning, 0-ULP bit-exact, `0 B` spill. |
| [wave16-kernel-fusion-dispatch-reduction](wave16-kernel-fusion-dispatch-reduction/README.md) | **Wave 16 (4A–4F) + Tap/v2 Fix:** Draft Q8/tail, GDN MMQ-Q8/conv-prep, MoE Q8/ShExp, 80× HC Pre-MLP DPP `Q6_K`, QSA prep + O(N) radix Top-K mask, KV-pad `512` (`0` rebuilds), plus `attn_mix.cur` tap & GGUF v2 (`-872` ops/cyc `2,056→1,185`, `12.27 ms/step`, `244.2 / 183.2 / 166.8 t/s`). |
| [wave15-spec-latency-reduction](wave15-spec-latency-reduction/README.md) | **Wave 15 (Phases 0–4):** Unprofiled 7-phase timer, pinned H2D staging + batched D2D (`29→3`), 2-slot draft cgraph cache, 2-stage GPU greedy argmax (`3.97 MB→16 B`), 32-slot LRU graph pool (`0` eager), 8 bit-exact fusions (`16.81→14.01 ms/step`, `-403` ops/cyc). |
| [wave14-v2-framework](wave14-v2-framework/README.md) | **Wave 14:** Modular v2.0 optimizer framework, 5-op zero-carry HIP `IQ2_S`/`IQ3_S`, batched `Q6_K`/`Q8_0` MMVQ, `VocabTrim=98304`, opt-in `--ngram` (`133.7 / 107.8 / 96.9 t/s`). |
| [wave12-qwen4-ple-fusions](wave12-qwen4-ple-fusions/README.md) | **Waves 12–13:** PLE physical RAM residency (`--lazy-mode off`), 57K/120K profiles, Strata `rocBLAS` 44-shape LUT & `QSAROWS`, `SHGATE`, DFlash2 fusions, and `llm-hip-qwen4-64` launcher. |
| [wave11-vram-speculative](wave11-vram-speculative/README.md) | **Wave 11:** Shared target/draft scratch arena (`-174…-463 MiB`), `mmproj-Q8_0` GPU vision, MTP `nmax=2`, HIP prefill profiling & `Q8_0 -> rocBLAS` (`+9.0%–24.5%` prefill). |
| [qwen4-35b-a3b](qwen4-35b-a3b/README.md) | Initial Qwen4-35B-A3B (`qwen4exp`) port & Waves 1–6 over upstream `59b7165`. |

---

## 2. Qwen3.8-27B (`Phase 0 & Waves 1–10`)

| Folder | Scope & Headline Result |
|---|---|
| [wave10-vskip-vocabtrim](wave10-vskip-vocabtrim/README.md) | **Wave 10:** Zero-V-Load tile skipping (`ATTN_V7=6/7`), DFlash2 `VocabTrim=98304`, Anchor-Column Skip, `ngram-mod,draft-dflash` chaining, PR #33373 replay fix (`119.9 t/s` @ 64K / `103.7 t/s` @ 128K coding). |
| [wave9-wide-draft](wave9-wide-draft/README.md) | **Wave 9:** `cols = 7 \| 8` kernels and empirical proof of the `n_max = 4` ridge point on RX 7900 XT. |
| [wave8b-fusions](wave8b-fusions/README.md) | **Wave 8B:** Mixed SwiGLU (57/64 layers), `dot_v8`, non-temporal KV loads (strict 0-ULP baseline: `109.4 t/s` @ 128K copy). |
| [wave8a-fusions](wave8a-fusions/README.md) | **Wave 8A:** `IQ3_S` LDS+panel, SwiGLU fusions, Wave32 GDN scan. |
| [wave7-attention](wave7-attention/README.md) | **Wave 7:** Zero-LDS 16-wave decode attention, partial-tile prefill. |
| [wave6-matvec](wave6-matvec/README.md) | **Wave 6:** Decode-once quantized MatVecs, inline `Q8KPanel32`, stock-vs-Wave-6 tables. |
| [wave1-5-fusions](wave1-5-fusions/README.md) | **Waves 1–5:** Activation cache (`rdna3_act_cache`) and core decode fusions. |
| [rdna3-decode](rdna3-decode/README.md) → [v2](rdna3-decode-v2/README.md) → [v3](rdna3-decode-v3/README.md) → [v3.1](rdna3-decode-v3.1/README.md) → [v3.2](rdna3-decode-v3.2/README.md) | Early native Wave32 decode attention & MatVec iterations (Phase 0). |
| [decode-attention](decode-attention/), [long-context-attention](long-context-attention/README.md), [hip-prefill](hip-prefill/README.md), [prompt-matmul](prompt-matmul/README.md), [vulkan-fast-128](vulkan-fast-128/README.md) | Decode/prefill attention, prompt matmul, and original Vulkan baseline. |
| [iq4-layout](iq4-layout/README.md), [iq4-columns](iq4-columns/README.md), [iq4-activations](iq4-activations/README.md), [activation-quantization](activation-quantization/README.md), [projection-reuse](projection-reuse/README.md), [weight-projections](weight-projections/README.md), [ffn-swiglu](ffn-swiglu/README.md) | Weight layout, activation panel, and FFN SwiGLU sub-studies. |
| [weighted-rmsnorm](weighted-rmsnorm/README.md), [softplus-gate](softplus-gate/README.md), [decode-fusions](decode-fusions/README.md), [conv-concat](conv-concat/README.md), [rollback-slots](rollback-slots/README.md), [draft-width](draft-width/README.md), [draft-selection](draft-selection/README.md) | GDN micro-fusions, shared rollback slots (`-141` launches/cyc), and draft width/selector studies. |
| [context-tuned](context-tuned/README.md), [context-tuned-v2](context-tuned-v2/README.md) | Early combined serving builds. |

---

## 3. Inkling-2-Mini (`Wave 9`)

| Folder | Scope & Headline Result |
|---|---|
| [inkling2-mini](inkling2-mini/README.md) | Inkling-2-Mini (`inkling2_loop` NVFP4 MoE + `dspark`) port over upstream `441d04598` (`185.4 t/s` copy, `186.9 t/s` warm coding, 100% bit-exact). |

---

## 4. Cross-Model Profiling, Quality & Hardware Studies

| Folder | Scope |
|---|---|
| [runtime-speculative-optimization](runtime-speculative-optimization/README.md) | HIP Graph interposer (`graph_trace.cpp`), Experiments A/B/E/F, [external research matrix](runtime-speculative-optimization/external-research-matrix.md), and [rejected experiments ledger](runtime-speculative-optimization/rejected-experiments.md). |
| [answer-quality](answer-quality/README.md) | 290 coding cases, 189 held-out prompts, and 8 thinking tasks at 64K and 128K. |
| [gpu-profile](gpu-profile/README.md) | Legacy HIP event-trace tooling and per-version kernel breakdowns. |
| [hardware-tuning](hardware-tuning/README.md) | Power cap, memory clock, and undervolt curves vs throughput and `tok/J`. |
| [vllm-octave](vllm-octave/README.md) | vLLM + Octave KV comparison on 20 GB RX 7900 XT. |
