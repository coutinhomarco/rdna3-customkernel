# Optimization History

![Complete RX 7900 XT Journey from Stock ROCm/HIP through Wave 25](full_journey_from_stock_hip.png)

Chronological progression across all **26 waves** on the same workstation (**AMD Radeon RX 7900 XT 20 GB**, Linux, ROCm/HIP 7.x, HIP Graphs enabled, `K=q5_0 / V=q4_0`, greedy decoding). All Qwen4 Waves 1–26 commits are consolidated in the pre-patched fork [**`coutinhomarco/llama.cpp-rdna3`**](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt` @ `3878a89d5`). Pre-wave exploratory work (Vulkan baseline, HIP v1–v3.2) is archived in [EARLY_EXPERIMENTS.md](EARLY_EXPERIMENTS.md), and the granular early log is in [LEGACY_CHANGELOG.md](LEGACY_CHANGELOG.md).

---

## 1. Per-Model Progression Stacks

### Qwen4-35B-A3B (`UD-IQ3_S`, 256-Expert MoE + DFlash2-Q6_K-v2/v3, `K=3`)

| Milestone | `d=0` Core Avg | `d=0` Reasoning | `63.3K` Core Avg | `120K` Core Avg | Step Latency (`d=0` coding) | GPU Ops / Cycle |
|---|---:|---:|---:|---:|---:|---:|
| Stock ROCm/HIP `59b7165` (plain / MTP) | `66.0` / `92.6 t/s` | — | `56.2 t/s` *(W6)* | `41.3 t/s` *(W6)* | — | — |
| **Wave 11–13** (Shared scratch, PLE RAM, Strata, DFlash2) | `128.7 t/s` | — | `104.6 t/s` | `94.3 t/s` | — | — |
| **Wave 14** (Batched MMVQ, 5-op IQ2/IQ3, VocabTrim) | `133.7 t/s` | — | `107.8 t/s` | `96.9 t/s` | `16.81 ms` | `2,459` |
| **Wave 15** (Staged H2D, GPU argmax, 32-slot LRU, 8 fusions) | `163.4 t/s` | — | `141.8 t/s` | `—` | `14.01 ms` | `2,056` |
| **Wave 16 + Tap/v2** (Phases 4A–4F + `attn_mix.cur` + v2 GGUF) | `244.2 t/s` | `290.0 t/s` | `183.2 t/s` | `166.8 t/s` | `12.27 ms` | `1,185` |
| **Wave 17** (WS-1..WS-4 batched ckpts + Draft/MoE/QSA fusions) | `254.5 t/s` | `294.9 t/s` (4.47×) | `187.5 t/s` (3.33×) | `171.1 t/s` (4.14×) | `11.87 ms` | `1,058` (-57.0%) |
| **Wave 18** (WS-18C/D/B+A QSA long-context knee elimination) | **`257.4 t/s`** | **`300.0 t/s` (4.55×)** | `245.4 t/s` (4.37×) | `218.1 t/s` (5.28×) | `11.85 / 12.26 / 12.47 ms` | `~1,048` |
| **Wave 19** (WS-19A zero-copy ngram + `DFlash2-Q6_K-v3` on-policy) | `216.5` code / `221.2` agent | `293* t/s` | **`248.0 t/s`** (4.41×) | **`234.8 t/s`** (5.69×, peak `242.0`) | **`11.90 / 12.23 / 12.26 ms`** | **`~1,048`** |
| **Wave 20** (`c0739d8` + `AK 2..5` + `LUT` + `v4`) | **`293.4 t/s`** (`244.5` agent) | **`344.7 t/s`** | **`279.3 t/s`** (`v4`) | **`272.3 t/s`** (`v3`) | `11.62 ms` *(K=3)* | `~1,020` |
| **Waves 21–24** (`0dd6fc8`, `GSQ-RCO IQ3_S`) | `9.68 ms` `tgt` (`B=4 d=0`) | `—` | `263.0 t/s` (`17.27 GiB`) | **`281.4 t/s`** (`283.2` @ 256K+Vis) | `11.89 / 11.89 ms` *(64K/120K)* | `0` spill |
| **Wave 25** (`1c6df2aff`, `v5-gsq` + `upstream 758aae5ae`) | `291.5 / 305.4 t/s` | `411.6 t/s` | **`275.8 t/s`** (`17.21 GiB`) | **`289.6 t/s`** (`7.01×`, `17.83 GiB`) | `11.94–12.03 ms` *(REAL-12: `243.8`)* | **`70.1 MiB` GTT** (`-530 MiB` VRAM) |
| **Wave 26** (`3878a89d5`, `#94` WMMA + `#95` `OwnDispatch`) | `—` | `—` | `273.6 t/s` (`3,093 pp`) | `279.1 t/s` (`2,939 pp`) | **`11.76 ms`** *(REAL-12: `238.7`)* | **`3.57%` acq**, `86.1 MiB` GTT (`0-ULP`) |

### Qwen3.8-27B (`UD-IQ4_XS` + DFlash2-Q4_K_M, `n_max=4`)

| Milestone | 64K Coding | 128K Coding | 128K Exact Copy | 128K Cold Prefill | vs. Stock HIP (128K Coding) |
|---|---:|---:|---:|---:|---:|
| Stock `llama.cpp` `e6d624b9a` (Vulkan) | `59.9 t/s` | `44.4 t/s` | `57.6 t/s` | `329 t/s` | `1.31×` |
| Stock `llama.cpp` `e6d624b9a` (HIP) | `57.3 t/s` | `33.8 t/s` | `50.2 t/s` | `429 t/s` | `1.00×` |
| **Wave 6** (Decode-once MatVecs, `Q8KPanel32`) | — | — | `98.3 t/s` | — | — |
| **Wave 7** (Zero-LDS 16-wave attention) | — | — | `106.8 t/s` | — | — |
| **Wave 8B** (Strict 0-ULP bit-exact) | `82.0 t/s` | `77.2 t/s` | **`109.4 t/s`** | **`~620 t/s`** | **`2.28×`** |
| **Wave 10** (`ATTN_V7=7` + `VocabTrim` + `ngram-mod`) | **`119.9 t/s`** | **`103.7 t/s`** | — | — | **`3.07×`** |

### Inkling-2-Mini (`UD-Q3_K_XL` NVFP4 MoE + `dspark`, 64K)

| Milestone | Exact Copy | Coding (Cold / Warm) | Notes |
|---|---:|---:|---|
| Stock Upstream `441d04598` | `133.9 t/s` | `104.3 t/s` | Baseline |
| **Wave 9** | `157.6 t/s` (`+17.7%`) | `104.3 t/s` | Custom attention & runtime kernels |
| **Wave 9 + `ngram-mod,draft-dflash`** | **`185.4 t/s` (`+38.4%`)** | `104.0` / **`186.9 t/s`** | 100% bit-exact (`n-match=8`) |

---

## 2. Complete Wave Log (Phase 0 – Wave 26)

| Wave | Model Line | Theme | Highlights | Write-up |
|---|---|---|---|---|
| **Phase 0** | Qwen3.8-27B | Vulkan → native HIP | Vulkan flash-attention patch; HIP decode attention v1→v3.2; tiled prefill; IQ4_XS panel + SwiGLU; shared rollback slots; ~12 rejected screens | [EARLY_EXPERIMENTS.md](EARLY_EXPERIMENTS.md) |
| **1–5** | Qwen3.8-27B | Fusion + activation cache | HIP-Graph-safe `Q8_1`/`IQ4` panel cache, Add+RMS+Quant, direct GDN state (`-144 MB/step`), 4-in-1 conv super-fusion, QK-norm+mRoPE+FWHT (**+6–8%**, bit-exact) | [wave1-5-fusions](../outputs/wave1-5-fusions/README.md) |
| **6** | Qwen3.8-27B | Quantized MatVecs | Decode-once `Q4_K`/`Q5_K`/`Q6_K`/`IQ3` kernels, inline `Q8KPanel32`, pipelined `down_proj` (LM head `705 GB/s`, 93% roof, **+10–13%**) | [wave6-matvec](../outputs/wave6-matvec/README.md) |
| **7** | Qwen3.8-27B | Long-context attention | Zero-LDS 16-wave Q·Kᵀ, `exp2f` softmax, transposed V loads (`113 VGPR`, `0 B` spill; `-37%` @ 58K / `-29%` @ 121K isolated) | [wave7-attention](../outputs/wave7-attention/README.md) |
| **8A / 8B** | Qwen3.8-27B | FFN, GDN & NT loads | `IQ3_S` LDS grid + branchless sign trick (`-32%`), 57/64 fused SwiGLU layers, Wave32 GDN scan (`-40%`), `dot_v8`, non-temporal KV loads (strict baseline) | [wave8a](../outputs/wave8a-fusions/README.md) · [wave8b](../outputs/wave8b-fusions/README.md) |
| **9** | Qwen3.8 & Inkling | Wide drafts (`cols=7\|8`) & Inkling port | Proved `n_max=4` ridge point on 7900 XT (`n_max=7` regressed net speed); ported Inkling-2-Mini (**185.4 t/s** copy) | [wave9-wide-draft](../outputs/wave9-wide-draft/README.md) · [inkling2-mini](../outputs/inkling2-mini/README.md) |
| **10** | Qwen3.8-27B | Tile-skip + VocabTrim + n-gram | Zero-V-Load `ATTN_V7=7`, `VocabTrim=98304` (2.36× draft head), anchor skip, `ngram-mod,draft-dflash`, PR #33373 replay fix (**+46.1% @ 64K / +49.9% @ 128K**) | [wave10-vskip-vocabtrim](../outputs/wave10-vskip-vocabtrim/README.md) |
| **11** | Qwen4-35B-A3B | VRAM, MTP & Prefill | Shared target/draft scratch arena (`-174…-463 MiB`), `mmproj-Q8_0` GPU vision, MTP `nmax=2`, `Q8_0 -> rocBLAS` prefill (**+9.0%–24.5%**) | [wave11-vram-speculative](../outputs/wave11-vram-speculative/README.md) |
| **12–13** | Qwen4-35B-A3B | PLE, Strata & DFlash2 fusions | `--lazy-mode off` (`100%` PLE RAM), Strata `rocBLAS` 44-shape Tensile LUT (`+3.74%` prefill), `QSAROWS` indexer, `SHGATE`, DFlash2 conv/anchor fusions, `CHUNK=512` | [wave12-qwen4-ple-fusions](../outputs/wave12-qwen4-ple-fusions/README.md) |
| **14** | Qwen4-35B-A3B | v2.0 framework & batched MMVQ | Modular v2.0 skill, 5-op zero-carry HIP `IQ2_S`/`IQ3_S`, batched weight-reuse `Q6_K`/`Q8_0` MMVQ, `VocabTrim=98304`, opt-in `--ngram` (`133.7 / 107.8 / 96.9 t/s`) | [wave14-v2-framework](../outputs/wave14-v2-framework/README.md) |
| **15** | Qwen4-35B-A3B | Speculative pipeline latency | Unprofiled 7-phase timer, pinned H2D + batched D2D (`29→3`), 2-slot draft cgraph cache, 2-stage GPU argmax (`3.97 MB→16 B`), 32-slot LRU graphs (`0` eager), 8 fusions (`16.81→14.01 ms`, `-403` ops) | [wave15-spec-latency-reduction](../outputs/wave15-spec-latency-reduction/README.md) |
| **16** | Qwen4-35B-A3B | Mega-fusions & Tap/v2 fix | 6 fusion packages (Draft Q8/tail, GDN MMQ-Q8/conv-prep, MoE Q8/ShExp, 80× HC Pre-MLP DPP `Q6_K`, QSA prep + O(N) radix Top-K mask, KV-pad `512` `0` rebuilds) + `attn_mix.cur` tap & GGUF v2 (`-872` ops, `12.27 ms`, `244.2 / 183.2 / 166.8 t/s`) | [wave16-kernel-fusion-dispatch-reduction](../outputs/wave16-kernel-fusion-dispatch-reduction/README.md) |
| **17** | Qwen4-35B-A3B | Checkpoint batching & WS-4 fusions | Zero-VRAM `batch_copy_kernel` (`322→0` sync D2H, `-122 ms`), draft `conv_k2+add+norm+q8` (`-18`), 256-WG atomic last-block MoE Router+TopK (`-40`, `-291 µs`), deferred `moe_red+shgate` (`-39`), QSA `keep`-fill + `K`/`V` RoPE/FWHT+`set_rows` (`-30`), rejected `fattn-vec` short & cooperative `HC_DOWN_UP` (`-127` ops → `1,058`, `11.87 ms`, `254.5 / 187.5 / 171.1 t/s`, `0 B` spill) | [wave17-ws1-ws4-fusions](../outputs/wave17-ws1-ws4-fusions/README.md) |
| **18** | Qwen4-35B-A3B | QSA long-context knee (`0→120K`) | Fused indirect NT `Q5_0` `lightning_indexer` (`95 VGPR`, `-154 MB/step`, `-167…-277 MiB` VRAM); persistent device `kpool` + `32 B` analytic range mask (`t_target_inp` `265→10 µs` O(1)); multi-WG atomic last-block compact Top-K (`1,130→331 µs`); RDNA3 indirect-`kv_rows` GQA=8 `Q5_0/Q4_0` sparse FA (`84 VGPR`, `3,190→468 µs`, `2.86e-8` vs FP64). **`257.4 / 245.4 / 218.1 t/s` (`0K / 63.3K / 120K`), `300.0 t/s` reasoning, `12.26 / 12.47 ms/step` @ 63K/120K (`0 B` spill)** | [wave18-qsa-long-context](../outputs/wave18-qsa-long-context/README.md) |
| **19** | Qwen4-35B-A3B | `DFlash2` on-policy post-training + `ngram-mod` | Zero-copy `get_text_tokens_ptr()` + `needs_prompt()` fix (`a590ec4b1`); exact PyTorch `DFlash2` (`100.00%` top-1 / `0.999999` cos vs `llama.cpp`); native C++ `UD-IQ3_S` harvester (`4.89M` prefill / `726K` sup tokens); single-GPU ROCm post-training (`wd=0.0`, sparse-safe L2-SP, on-policy chain mask, `Q6_K-v3`). **`234.8 t/s` (`+16.7`, peak `242.0`) @ `120K`, `248.0 t/s` @ `63.3K`, `221.2 t/s` (`+16.3`, `10/12` wins) on unseen coding-agent replay, `216.5` `0K` coding / `196.9` `0K` PT-BR (`19.98 GiB` VRAM @ 120K)** | [wave19-dflash2-posttraining](../outputs/wave19-dflash2-posttraining/README.md) |
| **20** | Qwen4-35B-A3B | GDN/MMVF squeeze, `AK ∈ {2..5}`, `VocabTrim` LUT & `v4` | 0-ULP NT-load GDN replay scan (`-222 µs`), `BF16` `MMVF`, `B <= 6` wide verify, confidence-gated `Adaptive-K ∈ {2..5}` + lazy multi-`B` pool, frequency-remapped `VocabTrim=98304` LUT, `Draft-OPD` v4, GPU top-K readback (`#26`), prefill recovery + PLE `posix_fadvise` (`#61`/`#86`). **`293.4 / 279.3 / 272.3 t/s` (`0K / 63.3K / 120K`), `244.5 t/s` agent** | [wave20-kernel-squeeze-adaptive-k](../outputs/wave20-kernel-squeeze-adaptive-k/README.md) |
| **21–24** | Qwen4-35B-A3B (`GSQ-RCO`) | `GSQ-RCO IQ3_S` kernels, `IQ1_M` MMQ & LDS-only barriers | `Q8_0` HC up-pre (`600/600`), `K=512` MoE `down` `hw16`, `BF16` zero-LDS MMVF, `IQ1_M` fused MMQ + `IQ2_{S,XS,XXS}` `FUSE_MMQ_GLU`, `unpack_ksigns_u8`/`ggml_hip_iq_negate4_nibble`, `mmq_syncthreads_lds` (`0` `buffer_gl0_inv`), paired `k01 += 8` `ds_load_b64` (`107–128 VGPR`, `0 B` spill). **`263.0 / 281.4 t/s` (`64K / 120K`), `283.2 t/s` (`256K + GPU Vision` in `19.99 GiB`)** | [wave21-24-gsq-rco-iq3s](../outputs/wave21-24-gsq-rco-iq3s/README.md) |
| **25** | Qwen4-35B-A3B (`GSQ-RCO`) | `DFlash2 v5` on-policy + upstream `758aae5ae` merge | On-policy `DFlash2-Q6_K-v5-gsq` (`18/18` best, `+16.6%` tool_call / `+13.4%` long_ctx / `+7.1%` PT-BR) + `LUT v5` (`31.6×` PT-BR OOV drop) + `AK T=1.2`; merged `196` `upstream/master` commits (`1c6df2aff`) saving `524–535 MiB` VRAM (`70.1 MiB` GTT) & `+2.5–3.0%` prefill while preserving Wave 20A NT-load GDN. **`289.6 t/s` (`120K`, `7.01×`), `275.8 t/s` (`63.3K`), `268.0 t/s` (`Agent-12`), `243.8 t/s` (`REAL-12`)** | [wave25-dflash2-v5-upstream-merge](../outputs/wave25-dflash2-v5-upstream-merge/README.md) |
| **26** | Qwen4-35B-A3B (`GSQ-RCO`) | `#94` Prefill WMMA + `#95` Direct HSA AQL `OwnDispatch` | `BT=64` chunked BF16 WMMA GDN, dense `MMB` (`Q4_K`/`Q5_K`/`IQ4_XS` only), FA anti-spill `q_lds`; direct HSA AQL `OwnDispatch` + `GGML_RDNA3_KACQ()` (`3.57%` keeps acquire @ 63K, `0-ULP` parity @ `8K`/`63K`, COv4 Tensile `kernarg` & SDMA/event fence fixes). **`238.7 t/s` (`11.76 ms/step` `REAL-12`), `279.1 t/s` (`120K`), `3,093–3,120 pp` (`63K`), `86.1–94.1 MiB` GTT** | [wave26-prefill-wmma-own-dispatch](../outputs/wave26-prefill-wmma-own-dispatch/README.md) |

---

## 3. Cross-Model Side Studies

| Topic | Result | Link |
|---|---|---|
| Power cap / memory clock / undervolt (LACT) | `253 W` + `1275–1300 MHz` mem + `-50 mV` maximizes `tok/J`; `282 W` cap gives `+3–4%` speed for `-6%` efficiency | [hardware-tuning](../outputs/hardware-tuning/README.md) |
| HIP Graph-enabled profiling & rejected experiments | `graph_trace.cpp` interposer (Experiments A/B/E/F), external research matrix, rejected ledger | [runtime-speculative-optimization](../outputs/runtime-speculative-optimization/README.md) |
| vLLM + Octave KV comparison | `189` prompt / `9.3` coding tok/s @ 64K on 20 GB | [vllm-octave](../outputs/vllm-octave/README.md) |
| Answer quality verification | 290 coding cases, 189 held-out, 8 thinking tasks at 64K/128K | [answer-quality](../outputs/answer-quality/README.md) |
