# Wave 16: RDNA3 (`gfx1100`) Kernel Fusion & Dispatch Reduction (`Phase 4A` → `Phase 4F`)

**Hardware:** AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, 20,464 MiB GDDR6, 80 MiB Infinity Cache, ROCm/HIP 7.x)  
**Target Model:** `Qwen4-35B-A3B-UD-IQ3_S` + `Qwen4-35B-A3B-DFlash2-Q6_K` (`--spec-type draft-dflash2 --spec-draft-n-max 3`, `-ctk q5_0 -ctv q4_0`, `-ub 512`, `CHUNK=512`)  
**Base Engine:** `llama.cpp-rocm` (`wave12-qwen4-opt`, Wave 15 `9e2f6a1` → Wave 16 `98f0d69`)

## Executive Summary

![Wave 14 to Wave 16 + Tap/GGUF v2 Progression](wave16_progression_comparison.png)

Starting from Wave 15 (`9e2f6a1`), we executed a strict 6-phase kernel fusion and dispatch reduction campaign (**Phase 4A → Phase 4F**), with every phase independently flag-gated (`GGML_RDNA3_*`, default `0`), isolated in its own commit, audited for **0 B register spill** via `llvm-readobj --notes`, verified for dispatch delta with `roctracer` HCC traces, and validated against a strict **0-ULP bit-exact greedy parity gate** (`sha256 = 2fb4d6351d631be0`, `acc = 164/462`, `eager = 0`):

| Metric (`coding` `K=3`, same-session) | Wave 15 Baseline (`9e2f6a1`) | Wave 16 4A–4F (`98f0d69`) | **Wave 16 + Tap/v2 (`eaafcf9`)** | Total Delta (W15 → W16+Tap) |
|---|---:|---:|---:|---:|
| **Unprofiled Step Latency (med / P95)** | `14.679 / 14.960 ms` | `12.334 / 12.461 ms` | **`12.272 / 12.461 ms`** | **`-2.407 ms` (`-16.4%`)** |
| **Target Verify GPU (`tgt_gpu`, med)** | `13.093 ms` | `10.905 ms` | **`10.813 ms`** | **`-2.280 ms` (`-17.4%`)** |
| **Draft Forward GPU (`dft_fwd`, med)** | `1.157 ms` | `1.018 ms` | **`1.026 ms`** | **`-0.131 ms` (`-11.3%`)** |
| **GPU Kernel Launches / Cycle (`roctracer`)** | `2,056.0` (`1,842`/`214`) | `1,209.0` (`1,049`/`160`) | **`1,184.0`** (`1,024`/`160`) | **`-872.0` (`-42.4%`)** |
| **Mid-Gen Graph Rebuilds / Eager Fallbacks** | `3` reb / `0` eager | `0` reb / `0` eager | **`0` reb / `0` eager** | **Eliminated** |
| **Coding (`d=0`, `K=3 Q6_K`)** | `137.48 t/s` (`35.5%` acc) | `165.52 t/s` (`35.5%` acc) | **`198.45 t/s`** (`51.9%` acc) | **`+60.97 t/s` (`+44.3%`)** |
| **Core 3-Workload Avg @ `d=0` (`ctx=64K`)** | `163.35 t/s` *(pre-rb)* | — | **`244.15 t/s`** *(reasoning **`290.0`**)* | **`+49.5%`** (`1.064 tok/J`) |
| **Core 3-Workload Avg @ `63.3K` (`ctx=64K`)** | `141.82 t/s` *(pre-rb)* | — | **`183.16 t/s`** (`15.8 ms/step`) | **`+29.1%`** (`0.856 tok/J`) |
| **Core 3-Workload Avg @ `120K` (`ctx=128K`)** | `96.94 t/s` *(W14)* | — | **`166.81 t/s`** (`17.1 ms/step`) | **`+72.1%`** (`0.787 tok/J`) |
| **Audited Register Spills (124 kernel variants)** | `0 B` | `0 B` | **`0 B`** | **0 spills** |

> **Hardware Clock Baseline Note:** A power outage rebooted the workstation mid-Phase 4C (`2026-12-05 20:45:50`), changing steady-state decode SCLK from `~3160 MHz` (`~250 W`) to `~2880 MHz` (`~211 W`, MCLK `1349 MHz`), a uniform `+4.75%` step-time shift (`W15_3D_on`: `14.013 ms / 143.61 t/s` pre-reboot vs `14.679 ms / 137.48 t/s` post-reboot). All 7 rows of the Wave 16 matrix ([`data/ab_results.json`](data/ab_results.json)) and all `d=0`/`63K`/`120K` long-context runs were measured post-reboot at `2880 MHz` SCLK / `~211 W`.

---

## Cumulative Benchmark Matrix (`W15_3D_on` → `W16_4F`)

Measured unprofiled on the fixed 320-token coding prompt (`n_predict=320`, 128 steady-state cycles analyzed), toggling each phase's flags cumulatively with `HSA_ENABLE_SDMA` and `AMD_DIRECT_DISPATCH` at defaults:

| Config | Throughput (`t/s`) | Step Med / P95 (`ms`) | `tgt_gpu` (`ms`) | `kv_gpu` (`ms`) | `fwd_gpu` (`ms`) | `ver` / `gap` (`ms`) | `srv_p95` (`ms`) | HCC Ops/Cyc | Rebuilds | Eager | Acceptance | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`W15_3D_on`** | `137.48` | `14.679 / 14.960` | `13.093` | `0.124` | `1.157` | `0.006 / 0.026` | `0.254` | `2,056` | `3` | `0` | `164/462` | `2fb4d6351d631be0` |
| **`W16_4A`** | `139.11` | `14.492 / 14.690` | `13.064` | `0.122` | `1.015` | `0.006 / 0.027` | `0.062` | `2,002` | `3` | `0` | `164/462` | `2fb4d6351d631be0` |
| **`W16_4B`** | `144.66` | `13.946 / 14.253` | `12.522` | `0.122` | `1.017` | `0.006 / 0.025` | `0.062` | `1,762` | `3` | `0` | `164/462` | `2fb4d6351d631be0` |
| **`W16_4C`** | `148.57` | `13.610 / 13.749` | `12.191` | `0.122` | `1.016` | `0.005 / 0.025` | `0.040` | `1,562` | `3` | `0` | `164/462` | `2fb4d6351d631be0` |
| **`W16_4D`** | `159.28` | `12.696 / 12.851` | `11.266` | `0.123` | `1.017` | `0.006 / 0.026` | `0.063` | `1,329` | `3` | `0` | `164/462` | `2fb4d6351d631be0` |
| **`W16_4E`** | `164.01` | `12.306 / 12.490` | `10.877` | `0.122` | `1.016` | `0.005 / 0.024` | `0.047` | `1,209` | `3` | `0` | `164/462` | `2fb4d6351d631be0` |
| **`W16_4F`** | **`165.52`** | **`12.334 / 12.461`** | **`10.905`** | **`0.122`** | **`1.018`** | **`0.005 / 0.015`** | **`0.028`** | **`1,209`** | **`0`** | **`0`** | **`164/462`** | **`2fb4d6351d631be0`** |

**HIP-Graph Invariants (`W16_4F`):** `TGT`: `128/128` graph hits (`0` updates, `128/128` cgraph reused, `chunks_med=14`, `set_async_med=1`); `DFT_KV`: `128/128` hits (`chunks_med=1`, `set_async_med=1`); `DFT_FWD`: `128/128` hits (`chunks_med=1`, `set_async_med=1`).

---

## Per-Phase Breakdown & Engineering Details

### Phase 4A — Draft Q8 Elision & Post-TopK Selector Tail Fusion ([`0001`](patches/0001-perf-wave16-Phase-4A-draft-Q8-elision-and-post-TopK-.patch), `a69c5254d`)
- **Env Flags:** `GGML_RDNA3_FUSE_DRAFT_Q8=1`, `GGML_RDNA3_FUSE_DRAFT_TAIL=1`
- **Impact:** `-54` dispatches/cycle (`DFT q=2: 214 → 160`), `fwd_gpu: 1.157 → 1.015 ms` (`-0.142 ms`), `step: 14.679 → 14.492 ms`.
- **Mechanisms:**
  1. Extended the `rdna3_rms_norm_mul_q8_2048_exact` Q8_1 elision predicate to match draft `cgraph` tensor/view descriptors, removing redundant downstream `quantize_q8_1` dispatches on `DFT_FWD` and `DFT_KV`.
  2. Added `rdna3_dflash2_post_topk_pack_q6k` (`VGPR=25, SGPR=37, LDS=48 B, 0 B spill`), fusing the post-TopK gather/normalize/pack tail of the DFlash2 draft head into a single kernel.

### Phase 4B — GDN MMQ-WMMA Q8 Emission & Conv-Prep/SP-Gather Fusion ([`0002`](patches/0002-wave16-4B-fuse-GDN-MMQ-WMMA-Q8-emission-and-conv-pre.patch), `c74d8e431`)
- **Env Flags:** `GGML_RDNA3_GDN_MMQ_NORM=1`, `GGML_RDNA3_GDN_FUSE_CONV_PREP=1`
- **Impact:** `-240` dispatches/cycle (`TGT q=1: 1,842 → 1,602`), `tgt_gpu: 13.064 → 12.522 ms` (`-0.542 ms`).
- **Mechanisms:**
  1. `rdna3_gdn_norm_sigmoid_mmq_q8_128` (`VGPR=39, SGPR=25, LDS=0 B, 0 B spill`, `30×/cyc`, `3.01 µs`): directly emits the `mmq_few_wmma` Q8_1 activation layout from post-GDN `RMS_NORM + MUL + SIGMOID + MUL`, eliminating `30× quantize_mmq_few_q8_1`.
  2. `rdna3_gdn_conv_prep_silu_l2norm_128` (`VGPR=67, SGPR=54, LDS=0 B, 0 B spill`, `30×/cyc`, `4.85 µs`): fuses `SP-gather + conv-state concat + SSM_CONV + SILU + Q/K L2-norm` across all 30 GDN layers.

### Phase 4C — MoE Q8 + SwiGLU-Q8 & Shared-Expert Gate+HC_POST Fusion ([`0003`](patches/0003-wave16-4C-fuse-MoE-Q8-SwiGLU-Q8-and-shared-expert-ga.patch), `39594bbc5`)
- **Env Flags:** `GGML_RDNA3_MOE_FUSE_Q8=1`, `GGML_RDNA3_FUSE_SHARED_EXPERT=1`
- **Impact:** `-200` dispatches/cycle (`TGT q=1: 1,602 → 1,402`), `tgt_gpu: 12.522 → 12.191 ms` (`-0.331 ms`).
- **Mechanisms:**
  1. Fused routed MoE Q8 quantization and SwiGLU-Q8 emission across all 40 MoE layers with exact `d * warp_reduce_sum<32, true>((int) q)` `block_q8_1` min-terms.
  2. Fused shared-expert gate sigmoid + scale + `HC_POST` accumulation.
  3. **Critical parity guard:** Always guard `add_alloc_dep` anti-aliasing edges with `ne[1] <= 8` so 47-token prefill memory layout is never perturbed (prevents prefill FMA reordering drift).

### Phase 4D — Hyper-Connection Pre-MLP Mega-Fusion & HC_POST+RMSNorm+Q8 ([`0004`](patches/0004-wave16-4D-fuse-80-HC-pre-MLP-chains-and-HC_POST-RMSN.patch), `6c69a3b70`)
- **Env Flag:** `GGML_RDNA3_FUSE_HC_PRE_MLP=1`
- **Impact:** **`-233` dispatches/cycle** (`TGT q=1: 1,402 → 1,169`), **`tgt_gpu: 12.191 → 11.266 ms` (`-0.925 ms`, `+10.71 t/s` — single largest Wave 16 win!)**.
- **Mechanisms:**
  1. `rdna3_hc_down_scale_silu_q8_0<NC>` (`mmvq.cu`, `VGPR=28` at `NC=4`, `LDS=1920 B`, `0 B spill`, `80×/cyc`, `5.17 µs`): fuses `Q8_0` MatVec (`8192→260`) + `SCALE` + `VIEW(256)` + `SILU` with exact per-lane cross-warp reduction matching `mul_mat_vec_q`.
  2. `rdna3_hc_up_pre_q6_K<NC, ...>` (`mmvq.cu`, `64` blocks × `1024` threads = `64` half-warps, 2 `Q6_K` rows/half-warp, `VGPR=49` at `NC=4`, `LDS=3200 B`, `0 B spill`, `80×/cyc`, `7.70 µs` vs `9.20 + 3.08 = 12.28 µs` unfused): fuses `Q6_K` (`256→8192`) + `DSV4_HC_PRE_GATED` + `Q8`/`Q8_EXACT`/`MMQ` emission and eliminates **`20.5 MB/step`** of `hc_gate` DRAM roundtrip. Using hardware DPP `warp_reduce_sum<16>` (`1→2→4→8`) matched `warp_reduce_sum<32, true>` 0-ULP while cutting 5 VGPRs vs `__shfl_xor_sync`.
  3. `rdna3_hc_post_rms_norm_mul_q8_2048` (`VGPR=20, LDS=72 B`, `40×/cyc`, `2.10 µs`) and `rdna3_shgate_hc_post_rms_norm_mul_q8_2048` (`VGPR=27, LDS=0 B`, `33×/cyc`, `2.84 µs`).

### Phase 4E — Sparse Attention (QSA) Prep & HIP-Graph-Safe Indexer Top-K Mask ([`0005`](patches/0005-wave16-4E-fuse-QSA-sparse-attn-prep-and-HIP-graph-sa.patch), `e293c0242`)
- **Env Flags:** `GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1`, `GGML_RDNA3_FUSE_INDEXER_TOPK=1`
- **Impact:** `-120` dispatches/cycle (`TGT q=1: 1,169 → 1,049`; QSA layer `38 → 26` kernels), `tgt_gpu: 11.266 → 10.877 ms` (`-0.389 ms`).
- **Mechanisms:**
  1. `rdna3_qsa_pack_zero_set_rows` (`set-rows.cu`, `VGPR=41` for `Q5_0`, `10×/cyc`, `4.75 µs`, `-20` launches): fuses `FILL(0) + CONCAT + RESHAPE + [VIEW] + SET_ROWS`.
  2. `rdna3_qsa_kpool_mean_norm_rope_set_rows_128` (`rope.cu`, `VGPR=28` for `Q5_0`, `LDS=1032 B`, `10×/cyc`, `7.44 µs`, `-70` launches): fuses `CONT + 3×ADD + SCALE + RMS_NORM + MUL + RESHAPE + ROPE(IMRoPE) + RESHAPE + SET_ROWS`. **Bugfix note:** `GGML_ROPE_TYPE_VISION` (`24 = 16|8`) overlaps bit 3 with `MROPE` (`8`) and `IMROPE` (`40`), so checking `mode == GGML_ROPE_TYPE_VISION` (not bitwise `&`) is required to match Qwen4 IMRoPE.
  3. `ggml_cuda_lightning_indexer_const_w` (`lightning-indexer.cu`, `10×/cyc`, `-10` launches): fuses constant `FILL(weights)` directly into `lightning_indexer_kernel_qsa_rows`.
  4. `rdna3_indexer_topk_mask_kernel` (`top-k-mask.cu`, `VGPR=35, SGPR=78, LDS=1100 B, 0 B spill`, `10×/cyc`, `5.70 µs`, `-20` launches): replaces `k_argsort_f32_i32` + `copyBufferRectAligned` + `TOP_K_MASK` with a 100% HIP-graph-safe fused kernel (fast path when `n_top >= n_pool`, O(N) 4-pass 8-bit MSB radix select with exact lowest-index stable tie-breaking when `n_top < n_pool`). Verified **19/19 PASS (`mismatches = 0`)** across `N ∈ {64, 512, 2048, 8192, 32768}`, random distributions, heavy duplicate ties, all-equal ties, `-0.0/+0.0`, and `-INFINITY` via [`tools/test_indexer_topk_mask.cpp`](tools/test_indexer_topk_mask.cpp).

### Phase 4F — Zero Mid-Gen KV-Bucket Graph Rebuilds & Server-Loop Yield Fix ([`0006`](patches/0006-wave16-4F-eliminate-mid-gen-KV-bucket-graph-rebuilds.patch), `98f0d6944`)
- **Env Flag:** `GGML_RDNA3_KV_PAD_STRIDE_FIX=1` (default `0`; `=1` sets KV pad `512` / kpool quantum `128`, or accepts an explicit multiple of `256` such as `1024`)
- **Impact:** Eliminated **all 3** mid-generation graph rebuilds (`reb: 3 → 0`, `128/128` steady-state hits across `TGT`/`DFT_KV`/`DFT_FWD`), cut `t_draft_host_gap_ms` nearly in half (`0.024 → 0.015 ms`), cut `t_other_srv_ms` P95 (`0.047 → 0.028 ms`, vs `0.254 ms` in `W15_3D_on`), and lifted end-to-end throughput `164.01 → 165.52 t/s` (`+1.51 t/s`).
- **Mechanisms:**
  1. Raised KV pad quantum `256 → 512` in `llama_kv_cache::get_n_kv` / `get_n_kv_rows` and `kpool_pad` quantum `64 → 128` in `llama-memory-hybrid-idx.cpp`.
  2. Hashed `GGML_TENSOR_FLAG_OUTPUT` nodes across the last 64 nodes (+ last 8 nodes) in `ggml_cuda_graph_get_key`, preventing `n_outputs=1` prefill-tail graphs from colliding with `n_outputs=4` steady-state verification slots.
  3. Added a block-level `-INFINITY` early-skip to `lightning_indexer_kernel_qsa_rows` (VGPR actually dropped `113 → 112`, `0 B` spill), making masked padded pool tail blocks nearly free.
  4. Skipped the redundant `queue_tasks.yield_to_queue` OS thread handoff around the `0.12 ms` `common_speculative_process` call when `has_output` is true (metrics/HTTP tasks were already serviced during the immediately preceding `11 ms` `ctx_tgt` yield).

---

## Final `roctracer` HCC Trace Breakdown (`W16_4F`, All Flags ON)

Captured across 5 steady-state decode cycles ([`data/hcc_summary.json`](data/hcc_summary.json)):
- **Total GPU ops/cycle:** **`1,209.0`** (`TGT q=1: 1,049.0`, `DFT q=2: 160.0`; **`-847.0` / `-41.2%`** vs Wave 15's `2,056.0`, and **`-1,250.0` / `-50.8%`** vs Wave 14's `2,459.0`!)
- **Active GPU compute time:** **`10.132 ms/cyc`** (**`82.1%`** of `12.334 ms` unprofiled step latency)

| Rank | Kernel | Calls / Cyc | Active ms / Cyc | Avg µs / Call | Wave 16 Origin |
|---:|---|---:|---:|---:|---|
| 1 | `mul_mat_vec_q_moe` | 80.0 | 2.512 | 31.40 | Routed MoE (`IQ3_S`) |
| 2 | `mul_mat_vec_q` | 211.0 | 2.156 | 10.22 | Down from `411.0` in W15 (`-200`) |
| 3 | `mul_mat_q_few_wmma` | 60.0 | 1.456 | 24.27 | WMMA MMQ projections |
| 4 | `rdna3_hc_up_pre_q6_K` | 80.0 | 0.616 | 7.70 | **Phase 4D** (`Q6_K` + `HC_PRE` + `Q8/MMQ`) |
| 5 | `rdna3_hc_down_scale_silu_q8_0` | 80.0 | 0.413 | 5.17 | **Phase 4D** (`Q8_0` + `SCALE` + `SILU`) |
| 6 | `flash_attn_ext` | 15.0 | 0.349 | 23.25 | 10 QSA + 5 Draft FA layers |
| 7 | `gated_delta_net` | 30.0 | 0.257 | 8.55 | 30 GDN recurrence layers |
| 8 | `topk_moe_cuda` | 40.0 | 0.248 | 6.21 | MoE top-8 routing |
| 9 | `mul_mat_vec_f` | 45.4 | 0.245 | 5.41 | FP32 matvecs |
| 10 | `lightning_indexer_kernel_qsa_rows` | 10.0 | 0.158 | 15.83 | **Phase 4E/4F** (const-w + `-INF` skip) |
| 11 | `mul_mat_f` | 17.6 | 0.154 | 8.75 | FP32 batched matmuls |
| 12 | `rdna3_gdn_conv_prep_silu_l2norm_128` | 30.0 | 0.145 | 4.85 | **Phase 4B** |
| 13 | `rms_norm_mul_rope_f32` | 25.0 | 0.104 | 4.17 | QSA Q-norm + Draft RoPE |
| 14 | `rdna3_rms_norm_mul_rope_fwht256_f32` | 20.0 | 0.100 | 5.00 | Wave 15 (3C) |
| 15 | `rdna3_shgate_hc_post_rms_norm_mul_q8_2048` | 33.0 | 0.094 | 2.84 | **Phase 4C/4D** |
| 16 | `rdna3_gdn_norm_sigmoid_mmq_q8_128` | 30.0 | 0.090 | 3.01 | **Phase 4B** |
| 17 | `k_set_rows_quant` | 20.0 | 0.088 | 4.42 | QSA KV cache writes |
| 18 | `moe_weighted_reduction_f32` | 40.0 | 0.084 | 2.11 | Routed MoE reduction |
| 19 | `rdna3_hc_post_rms_norm_mul_q8_2048` | 40.0 | 0.084 | 2.10 | **Phase 4D** |
| 20 | `rdna3_gdn_decay_gates_f32` | 30.0 | 0.074 | 2.48 | **Phase 4B** |
| 21 | `rdna3_qsa_kpool_mean_norm_rope_set_rows_128` | 10.0 | 0.074 | 7.44 | **Phase 4E** (`-70` launches) |
| 22 | `rdna3_indexer_topk_mask_kernel` | 10.0 | 0.057 | 5.70 | **Phase 4E** (`0` `k_argsort_f32_i32`) |
| 23 | `k_bin_bcast` | 35.0 | 0.054 | 1.55 | Remaining residual adds |
| 24 | `rdna3_qsa_pack_zero_set_rows_quant` | 10.0 | 0.048 | 4.75 | **Phase 4E** (`-20` launches) |
| 25 | `flash_attn_stream_k_fixup_uniform` | 15.0 | 0.038 | 2.55 | FlashAttention stream-K fixup |

---

## Addendum: Qwen4 DFlash2 Tap & Conversion Fixes (`eaafcf9a9` — **`196–266 t/s`**!)

After completing Wave 16, auditing `RadixArk/Qwen4-35B-A3B-Dflash2`'s low coding acceptance (`35.5%` / `2.05 AL` vs RadixArk's published `3.91` SPEED-Bench AL) uncovered **three interacting bugs** that were feeding mismatched features to the draft model:

1. **`src/models/qwen4exp.cpp` tap site ([`0007`](patches/0007-fix-qwen4exp-tap-attn_mix.cur-instead-of-hc_stream_m.patch), `eaafcf9a9`):** Upstream tapped `hc_stream_mean(res_hc)` (pre-PLE, pre-HC-mix, unnormalized 4-stream mean) instead of `attn_mix.cur` (`attn_in_next`, the post-PLE, post-RMSNorm, post-gated-HC-mix single stream entering attention). Switching to `attn_mix.cur` (guarded by `GGML_RDNA3_DFLASH2_ATTN_MIX_TAP`, default `1`) also eliminates all 5 `hc_stream_mean` subgraphs (**`-25` ops/cyc**: `1,209 → 1,184 ops/cyc`, `tgt_gpu 10.892 → 10.813 ms`, `step 12.367 → 12.272 ms`).
2. **Missing `+1` layer offset in `convert_qwen4_dflash2.py`:** `dflash.target_layers` was written as `[19, 23, 27, 31, 35]` instead of `[i + 1 for i in target_layer_ids]` = **`[20, 24, 28, 32, 36]`** (matching `conversion/qwen.py:991`, where layer `i`'s output = layer `i+1`'s input; layers `19, 23, 27, 31, 35` are Qwen4's QSA sparse-attention layers!).
3. **Wrong `dflash.attention.causal` in `convert_qwen4_dflash2.py`:** Hardcoded `False` instead of `config.json`'s `"is_causal": true`.

### Post-Fix Ablation & Multi-Workload Sweep ([`data/tap_v2_sweep.json`](data/tap_v2_sweep.json), `n_predict=320`, post-reboot stock clocks)

| Configuration | Coding (`t/s` / AL / Acc) | Reasoning (`t/s` / AL / Acc) | Tool Call (`t/s` / AL / Acc) | 3-Workload Mean | Step (`ms`) |
|---|---|---|---|---:|---:|
| `old_gguf + hc_mean` (`K=3`, `Q6_K`) | `164.82` (`2.051` / `35.5%`) | — | — | — | `12.367` |
| `v2_gguf + hc_mean` (`K=3`, `Q6_K`) | `168.61` (`2.105` / `37.2%`) | — | — | — | `12.344` |
| **`v2_gguf + attn_mix` (`K=3`, `Q6_K-v2`)** | **`196.58`** (`2.540` / **`51.9%`**) | **`242.06`** (`2.991` / **`67.0%`**) | **`223.42`** (`2.783` / **`60.3%`**) | **`220.69 t/s`** | **`12.272`** |
| **`v2_gguf + attn_mix` (`K=4`, `Q6_K-v2`)** | `197.08` (`2.735` / `44.4%`) | `255.49` (`3.556` / `65.3%`) | `211.32` (`2.936` / `49.2%`) | `221.30 t/s` | `13.897` |
| **`v2_gguf + attn_mix` (`K=4`, `Q8_0-v2`)** | **`198.51`** (`2.759` / `44.6%`) | **`257.70`** (`3.556` / `65.3%`) | `216.28` (`2.991` / `50.2%`) | **`224.16 t/s`** | `13.80` |
| **`v2_gguf + attn_mix` (`K=4`, `Q4_K_M-v2`)** | `190.96` (`2.667` / `42.5%`) | `257.49` (`3.556` / `65.3%`) | **`243.09`** (`3.368` / `60.2%`) | **`230.51 t/s`** | `13.83` |
| `v2_gguf + attn_mix` (`K=5`, `Q6_K-v2`) | `191.90` (`2.807` / `36.8%`) | **`266.49`** (`3.951` / `60.4%`) | `189.80` (`2.783` / `36.3%`) | `216.06 t/s` | `14.66` |
| `v2_gguf + attn_mix` (`K=7`, `Q6_K-v2`) | `170.06` (`2.783` / `25.8%`) | `264.59` (`4.324` / `48.9%`) | `190.89` (`3.107` / `30.7%`) | `208.51 t/s` | `16.28` |

- **Takeaways:** Fixing all 3 bugs jumped coding throughput from **`164.82 → 196.58–198.51 t/s` (`+19.3%–20.4%`)** and acceptance from **`35.5% → 51.9%`** at `K=3`, while pushing 3-workload mean throughput to **`220.7–230.5 t/s`** (with `reasoning` reaching **`266.5 t/s`** at `K=5`, `AL=3.95`, and `AL=4.32` at `K=7`), all on post-reboot stock clocks (`0` eager fallbacks, `0` mid-gen rebuilds, `1,184 ops/cyc`).

### Long-Context Validation (`d=0`, `63.3K`, `120K` — `bench_p0.py`, `n_predict=256`, `Q6_K-v2`)

Measured with full 5 Hz hardware telemetry ([`w16_tap_short_k3.json`](data/w16_tap_short_k3.json), [`w16_tap_60k_k3.json`](data/w16_tap_60k_k3.json), [`w16_tap_60k_k4.json`](data/w16_tap_60k_k4.json), [`w16_tap_120k_k3.json`](data/w16_tap_120k_k3.json)):

| Context Depth (`K`) | Coding (`t/s` / AL) | Reasoning (`t/s` / AL) | Tool Call (`t/s` / AL) | Edit/Copy / PT-BR | Core 3 Avg | Step (`ms`) | Prefill (`t/s`) | Peak VRAM / GTT | Avg `tok/J` |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **`d=0`** (`ctx=64K`, **`K=3`**) | **`198.45`** (`2.46`) | **`290.01`** (`3.56`) | **`243.99`** (`3.16`) | `243.01` / `174.98` | **`244.15 t/s`** *(All-5: `230.09`)* | `12.21–12.90` | — | `19,342 / 102 MiB` | **`1.064`** |
| **`63.3K`** (`ctx=64K`, **`K=3`**) | **`165.99`** (`2.64`) | **`199.22`** (`3.12`) | **`184.28`** (`2.94`) | — | **`183.16 t/s`** *(+29.1% vs W15)* | `15.61–15.91` | `3,050.7` | `19,420 / 110 MiB` | **`0.856`** |
| `63.3K` (`ctx=64K`, `K=4`) | `143.83` (`2.88`) | `169.26` (`3.41`) | `141.89` (`3.08`) | — | `151.66 t/s` *(falls off `QSAROWS` `NQ<=4`)* | `19.92–21.65` | `3,018.4` | `19,441 / 110 MiB` | — |
| **`120K`** (`ctx=128K`, **`K=3`**) | **`141.60`** (`2.44`) | **`184.60`** (`3.16`) | **`174.24`** (`3.01`) | — | **`166.81 t/s`** *(+72.1% vs W14)* | `17.05–17.22` | **`2,889.6`** | `19,995 / 110 MiB` | **`0.787`** |

- **`K=3` (`B=4`) is the decisive global winner across 0–128K:** While `K=4` (`B=5`) tied `K=3` at `d=0`, at `63.3K` context `B=5` falls out of our register-resident `QSAROWS` (`NQ=1..4`) kernel and hits the `mmq_few` cliff (`+4.3 ms/step`, dropping `183.16 → 151.66 t/s`). Keep **`--spec-draft-n-max 3`** across all context depths!

---

## How to Apply & Reproduce

```bash
# On top of Wave 15 (9e2f6a173):
git apply outputs/wave16-kernel-fusion-dispatch-reduction/patches/wave16-phases4A-4F-over-wave15-9e2f6a173.patch
git apply outputs/wave16-kernel-fusion-dispatch-reduction/patches/0007-fix-qwen4exp-tap-attn_mix.cur-instead-of-hc_stream_m.patch
# Or apply all 7 individual phase commits cleanly:
# git am outputs/wave16-kernel-fusion-dispatch-reduction/patches/000*.patch

# Re-convert RadixArk/Qwen4-35B-A3B-Dflash2 with causal=true and target_layers=[20,24,28,32,36]:
python3 outputs/wave16-kernel-fusion-dispatch-reduction/tools/reconvert_dflash2.py
llama-quantize Qwen4-35B-A3B-DFlash2-BF16-v2.gguf Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf Q6_K

# Build llama-server (set -DLLAMA_SPEC_TIMING_TRACE=ON to run the unprofiled A/B matrix):
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DLLAMA_SPEC_TIMING_TRACE=OFF
cmake --build build --target llama-server -j$(nproc)

# Enable all Wave 16 + Tap flags (keep HSA_ENABLE_SDMA unset and --spec-draft-n-max 3):
export GGML_RDNA3_FUSE_DRAFT_Q8=1 GGML_RDNA3_FUSE_DRAFT_TAIL=1
export GGML_RDNA3_GDN_MMQ_NORM=1 GGML_RDNA3_GDN_FUSE_CONV_PREP=1
export GGML_RDNA3_MOE_FUSE_Q8=1 GGML_RDNA3_FUSE_SHARED_EXPERT=1
export GGML_RDNA3_FUSE_HC_PRE_MLP=1
export GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1 GGML_RDNA3_FUSE_INDEXER_TOPK=1
export GGML_RDNA3_KV_PAD_STRIDE_FIX=1
export GGML_RDNA3_DFLASH2_ATTN_MIX_TAP=1

# Run full 7-row cumulative matrix + VGPR/LDS audit + roctracer HCC trace:
python3 outputs/wave16-kernel-fusion-dispatch-reduction/tools/run_final_matrix.py

# Run standalone Phase 4E radix-select Top-K unit test (19/19 cases):
hipcc -O3 --offload-arch=gfx1100 outputs/wave16-kernel-fusion-dispatch-reduction/tools/test_indexer_topk_mask.cpp -o /tmp/test_topk && /tmp/test_topk
```
