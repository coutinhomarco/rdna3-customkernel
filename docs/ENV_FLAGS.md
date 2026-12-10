# Environment Flag Reference (`GGML_RDNA3_*`)

All custom kernels and runtime optimizations are flag-gated and read once at startup. Every model line ships with a tuned launcher script that exports its recommended set while preserving any caller overrides.

- **Exact (0-ULP):** Bit-identical greedy output (`sha256` match) against stock kernels on all verified workloads.
- **Near-exact / Approx:** Documented FP32 reduction-order delta (`~1e-7`) or explicit attention tile-skipping threshold (`ATTN_V7=7`).

---

## 1. Qwen4-35B-A3B + DFlash2 (`Waves 11–26`)

Exported automatically by [`scripts/run-qwen4.sh`](../scripts/run-qwen4.sh) (portable) and [`outputs/wave12-qwen4-ple-fusions/llm-hip-qwen4-64`](../outputs/wave12-qwen4-ple-fusions/llm-hip-qwen4-64). Pre-patched source lives in [**`coutinhomarco/llama.cpp-rdna3`**](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt`).

### Runtime, HIP Graphs & Transfers

| Flag | Recommended (Default) | Wave | What It Does | Parity |
|---|---:|---:|---|---|
| `GGML_CUDA_GRAPH_CHUNK_SIZE` | `512` | 13/15 | Splits large target graphs (`>1024` nodes) into 512-node chunks to avoid quadratic `hipGraphInstantiate` pauses (`263.6 ms` at `0`); collapses small draft graphs (`≤1024` nodes) to 1 chunk | exact |
| `GGML_RDNA3_MULTI_GRAPH` | `1` (`1`) | 13/15 | 32-slot LRU HIP Graph pool (`0` eager fallbacks across `n_tokens = 1` / `K+1` / prefill transitions) | exact |
| `GGML_RDNA3_STAGED_H2D` | `1` (`1`) | 15 | 4-slot `1 MiB` pinned `hipHostMalloc` H2D staging + in-graph `rdna3_batched_d2d_copy` (`29 → 3` H2D calls/step) | exact |
| `GGML_RDNA3_GPU_ARGMAX` | `1` (`1`) | 15 | 2-stage deterministic `float4` on-GPU greedy argmax (`3.97 MB → 16 B` target D2H) | exact |
| `GGML_RDNA3_KV_PAD_STRIDE_FIX` | `1` (`0`) | 16 (4F) | KV pad `256 → 512` (`kpool_pad 64 → 128`), hashes `OUTPUT` nodes in graph key, `-INFINITY` indexer block skip, removes redundant server-loop yield (`reb 3 → 0`) | exact |
| `GGML_RDNA3_BATCH_COPY` | `1` (`1`) | 17 (WS-1) | Zero-VRAM `16 MiB` chunked `hipHostMallocMapped` `ggml_cuda_batch_copy_kernel` for HIP context checkpoints (`322 → 0` sync D2H, `-122 ms` req1) | exact |
| `GGML_RDNA3_PERSISTENT_KPOOL_META` | `1` (`1`) | 18 (WS-18D) | Persistent device-resident `dev_pool_cells`/`dev_pool_idxs` (`0.64 MiB`) with async delta sync, `32 B` analytic `I32 [2,B]` causal `pool_mask`, O(need) `fast_pad`, skip draft prompt copy (`t_target_inp` `265 → 10 µs` O(1)). **Requires `GGML_RDNA3_FUSE_INDEXER_TOPK=1`** when enabled. | exact |
| `LLAMA_SHARE_DRAFT_SCRATCH` | `1` (`1`) | 11 | Ref-counted shared compute `vbuffer` between target & drafter (`-174…-463 MiB` VRAM) | exact |
| `GGML_RDNA3_OWN_DISPATCH` | `1` (`1`) | 26 (#95) | Replays captured kernel-only HIP graph chunks directly onto the stream's HSA AQL queue with `HSA_FENCE_SCOPE_NONE` + in-kernel `GGML_RDNA3_KACQ()` (`3.57%` keeps acquire @ 63K) | exact |
| `GGML_RDNA3_OWN_DISPATCH_LOG` | `0` (`0`) | 26 (#95) | Logs captured exec chunks and kernels keeping packet acquire to `stderr` | exact |
| `GGML_RDNA3_OWN_DISPATCH_NO_DROP_ACQ` | `0` (`0`) | 26 (#95) | Diagnostic flag: keeps packet acquire on OwnDispatch packets without injecting `KACQ` magic | exact |

### GDN, MoE, Hyper-Connections & QSA Kernels

| Flag | Recommended (Default) | Wave | What It Does | Parity |
|---|---:|---:|---|---|
| `GGML_RDNA3_Q8_SMALL_K` | `2` | 12 | Small-K Q8_1 quantization & MatVec tuning | exact |
| `GGML_RDNA3_ROCBLAS_TUNE` | `1` (`1`) | 12 | Per-shape `rocBLAS 5.8.0` Tensile LUT for 44 Qwen4 `F16`/`BF16` GEMMs (`+3.74%` `pp2048`) | exact |
| `GGML_RDNA3_QSA_ROWS` | `1` (`1`) | 12 | Register-resident 4-head `QSAROWS` scorer (`NQ=1..4`) in `lightning-indexer.cu` | exact |
| `GGML_RDNA3_FUSE_MMQ_GLU` | `1` (`1`) | 13 | Fused gate/up/GLU MMQ path for prefill & decode | exact |
| `GGML_RDNA3_MMVQ_MMID_MAX` | `8` | 13 | Routes MoE `MUL_MAT_ID` decode (`B <= 8`) to Infinity-Cache-resident `mul_mat_vec_q_moe` | exact |
| `GGML_RDNA3_MMVQ_B4_WIDE` | `1` (`1`) | 13 | Wide `B=4` batched weight-reuse `Q6_K`/`Q8_0` MMVQ kernels | exact |
| `GGML_RDNA3_FUSE_FILL_REPEAT` | `1` (`1`) | 13 | Fuses `FILL + REPEAT` into a single vectorized fill | exact |
| `GGML_RDNA3_FUSE_SHGATE` / `_FULL` | `1` (`1`) | 12/13 | Fuses shared-expert gate dot product + sigmoid + mul + add | exact |
| `GGML_RDNA3_FUSE_HC_SCALE_SILU` | `1` (`1`) | 15 | Fuses HC `SCALE + [VIEW] + SILU + Q8_1` (`rdna3_scale_silu_q8_256`, 81 sites/step) | exact |
| `GGML_RDNA3_FUSE_GDN_CONV` | `1` (`1`) | 15 | Fuses GDN `SSM_CONV + SILU + Q/K L2-norm` (30 sites/step) | exact |
| `GGML_RDNA3_FUSE_GDN_GATES` | `1` (`1`) | 15 | Fuses GDN `ADD + SOFTPLUS + MUL` + `SIGMOID(beta)` (30 sites/step) | exact |
| `GGML_RDNA3_FUSE_GDN_NORM_GATE` | `1` (`1`) | 15 | Fuses post-GDN `RMS_NORM + MUL + SIGMOID + MUL + Q8_1` (30 sites/step) | exact |
| `GGML_RDNA3_FUSE_ATTN_FWHT_GATE` | `1` (`1`) | 15 | Fuses QSA `FWHT-64 + strided gate SIGMOID + MUL + Q8_1` (10 sites/step) | exact |
| `GGML_RDNA3_FUSE_ROPE_FWHT` | `1` (`1`) | 15 | Fuses QSA `RMS_NORM + MUL + IMRoPE + FWHT-256` (20 sites/step) | exact |
| `GGML_RDNA3_FUSE_SWIGLU_Q8` | `1` (`1`) | 15 | Fuses `SWIGLU + Q8_1` cache emission for shared experts & drafter (45 sites/step) | exact |
| `GGML_RDNA3_GDN_MMQ_NORM` | `1` (`0`) | 16 (4B) | Direct MMQ-WMMA Q8 layout emission from post-GDN norm+sigmoid (30×) | exact |
| `GGML_RDNA3_GDN_FUSE_CONV_PREP` | `1` (`0`) | 16 (4B) | Fuses GDN SP-gather + conv-state concat + `SSM_CONV` + `SILU` + L2-norm (30×) | exact |
| `GGML_RDNA3_MOE_FUSE_Q8` | `1` (`0`) | 16 (4C) | Fuses routed MoE Q8_1 quantization and SwiGLU-Q8 emission (40×) | exact |
| `GGML_RDNA3_FUSE_SHARED_EXPERT` | `1` (`0`) | 16 (4C) | Fuses shared-expert gate sigmoid + scale + `HC_POST` (`ne[1] <= 8` alloc-dep guarded) | exact |
| `GGML_RDNA3_FUSE_HC_PRE_MLP` | `1` (`0`) | 16 (4D) | Fuses 80× HC Pre-MLP (`Q8_0` down + 1024-thr DPP `Q6_K` up-pre, `-20.5 MB/step`) + `HC_POST+RMSNorm+Q8` (`-233` ops) | exact |
| `GGML_RDNA3_FUSE_SPARSE_ATTN_PREP` | `1` (`0`) | 16 (4E) | Fuses QSA pack-zero+`SET_ROWS` (`-20`), kpool mean+norm+IMRoPE+`SET_ROWS` (`-70`), const-weight indexer (`-10`) | exact |
| `GGML_RDNA3_FUSE_INDEXER_TOPK` | `1` (`0`) | 16 (4E) | Fuses `TOP_K + TOP_K_MASK` via HIP-graph-safe O(N) 4-pass 8-bit MSB radix select (`0` `k_argsort`) | exact |
| `GGML_RDNA3_FUSE_MOE_ROUTER_TOPK` | `1` (`1`) | 17 (WS-4c1) | 256-WG atomic last-block MoE Router GEMV + `topk_moe<256>` with partition-function cancellation (`-40` ops, `-291 µs/step`) | exact |
| `GGML_RDNA3_FUSE_MOE_RED_SHGATE` | `1` (`1`) | 17 (WS-4c2) | Defers `moe_weighted_reduction_f32` inline into `shgate+hc_post+rms_norm` (`-39` ops, `-63 µs/step`) | exact |
| `GGML_RDNA3_QSA_FILL_TKM_DEFER` | `1` (`1`) | 17 (WS-4b2) | Defers QSA `keep=FILL(0.0f)` into `rdna3_indexer_topk_mask_kernel` constant-mask path (`-10` ops) | exact |
| `GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS` | `1` (`1`) | 17 (WS-4b3) | Extends `rdna3_rms_norm_mul_rope_fwht256_f32` to quantize & scatter `Kcur` directly into `Q5_0` KV cache (`-10` ops) | exact |
| `GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS` | `1` (`1`) | 17 (WS-4b4) | Defers `Vcur` `FWHT-64` into `rdna3_fwht64_set_rows_q4_0` (`-10` ops) | exact |
| `GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0` | `1` (`1`) | 18 (WS-18C) | Fuses `GET_ROWS(k_storage[Q5_0], pool_cells) + RESHAPE + FILL + LIGHTNING_INDEXER` with NT `Q5_0` loads (`95 VGPR`, `-154 MB/step`, `-167…-277 MiB` VRAM) | exact |
| `GGML_RDNA3_SPARSE_TOPK_COMPACT` | `1` (`1`) | 18 (WS-18B) | Multi-WG (`G=32 × B`) atomic last-block Top-K (`29/33 VGPR`) emitting compact `kv_rows` + `kv_count` into `1.45 MiB` `rdna3_qsa_sparse_buf` (skips `960 KB/layer` dense `-INF` fill, `1,130 → 331 µs` @ 120K) | exact |
| `GGML_RDNA3_SPARSE_FA_GQA8` | `1` (`1`) | 18 (WS-18A) | RDNA3 indirect-`kv_rows` GQA=8 `Q5_0/Q4_0` sparse Flash Attention (`84 VGPR / 0 B spill`, exact FP32 Q·K/P·V, `3,190 → 468 µs` @ 120K) | FP32 exact (`2.86e-8` vs FP64) |
| `GGML_RDNA3_GDN_W32_FUSED` | `1` (`1`) | 20 (WS-20A) | 0-ULP NT-load `gated_delta_net_rdna3_8l_replay` + inline `decay_gates` (`-30` ops/step, `71 VGPR`) | exact |
| `GGML_RDNA3_BF16_MMVF` | `1` (`1`) | 20 / 21 | Zero-LDS Wave32 `rdna3_mul_mat_vec_bf16_f32` (`ne01 <= 512`, `B <= 6`, QSA `indexer.{q,k}_proj`) | near-exact |
| `GGML_RDNA3_WIDE_VERIFY_B6` | `1` (`1`) | 20 (WS-20B) | Extends `QSAROWS`, `moe_router_topk_256`, `mmq-few`, and `mmvq` wide decode to `B <= 6` (`K <= 5`) | exact |
| `GGML_RDNA3_ADAPTIVE_K` | `1` (`1`) | 20 (WS-20C) | Confidence-gated dynamic `K ∈ {2..5}` + lazy multi-`B` decode-verify graph pool | exact |
| `GGML_RDNA3_ADAPTIVE_K_TEMP` | `1.2` (`1.5`) | 25 | Softmax temperature calibrating Adaptive-K entropy thresholds (`1.2` optimal for `DFlash2 v5`) | exact |
| `GGML_RDNA3_GPU_TOPK_READBACK` | `1` (`1`) | 20 (`fea45f0`) | Exact GPU top-K target logit readback for sampled decoding (`top-k <= 64`, 60/60 parity) | exact |
| `GGML_RDNA3_QSA_SPLITK_WIDE` | `1` (`1`) | 20 (`fea45f0`) | Retuned QSA sparse-attention `split_k` (`MAX_SLICES=2304`) for `B=3..6` | exact |
| `GGML_RDNA3_MMAP_EVICT_GPU` | `1` (`1`) | 20 (`c0739d8`) | Evicts GPU-uploaded mmap pages (`POSIX_FADV_DONTNEED`) & prefetches CPU PLE tables | exact |
| `GGML_RDNA3_HC_UP_PRE_Q8_0` | `1` (`1`) | 21 (`0dd6fc8`) | `rdna3_hc_up_pre_kernel<GGML_TYPE_Q8_0>` + `4D2_hc_up_pre_q8_0` for `GSQ-RCO` `Q8_0` shared experts (`600/600`) | near-exact |
| `GGML_RDNA3_MOE_DOWN_HW16` / `_ROWS` | `1` / `0` (`1` / `4`) | 21 (`0dd6fc8`) | Half-warp `K=512` MoE `down` kernel (`IQ3_S`/`IQ3_XXS`/`IQ2_S`) with register reuse | exact |
| `GGML_RDNA3_GDN_CHUNKED_BF16` | `1` (`1`) | 26 (#94) | `BT=64` chunked BF16 WMMA GDN prefill kernel (`n_tokens >= 64`, `K=1`, `S_v=128`) on `RDNA3_0` | near-exact |
| `GGML_RDNA3_MMB` / `_MIN_T` | `1` / `512` | 26 (#94) | Dense-only WMMA `mmb_dense_kernel` + bounded-LRU BF16 activation cache for prefill (`ne11 >= 512`) | near-exact |
| `GGML_RDNA3_MMB_Q8_0` / `_Q6_K` / `_BF16W` | `0` (`0`) | 26 (#94) | Opt-in overrides to enable `MMB` on `Q8_0`/`Q6_K`/`BF16` (disabled by default: `rocBLAS` wins on `gfx1100`) | near-exact |

### DFlash2 Drafter Flags (Qwen4)

| Flag | Recommended (Default) | Wave | What It Does | Parity |
|---|---:|---:|---|---|
| `GGML_RDNA3_DFLASH2_ATTN_MIX_TAP` | `1` (`1`) | 16+ | Taps `attn_mix.cur` (`attn_in_next`) instead of `hc_stream_mean(res_hc)` (`-25` ops/cyc, requires v2 GGUF) | exact |
| `GGML_RDNA3_DFLASH2_VOCAB_TRIM` | `98304` | 14 | Zero-copy `output.weight` slice for DFlash2 draft LM head (skips `252 MiB/step`) | exact |
| `GGML_RDNA3_DFLASH2_SKIP_ANCHOR` | `1` (`1`) | 13 | Skips anchor-column draft LM head projection | exact |
| `GGML_RDNA3_FUSE_DFLASH2_CONV` | `1` (`1`) | 13 | Fuses 18-node `dflash2` grouped depthwise conv (`k=2`) into 1 kernel | exact |
| `GGML_RDNA3_FAST_TOPK` | `1` (`1`) | 15 | 2-stage single-pass block Top-K replacing 10-launch radix Top-K (`k<=32`) | exact |
| `GGML_RDNA3_DFLASH2_VOCAB_LUT` | path | 20 / 25 | Path to `vocab_remap_98304_v5.bin` (or `vocab_remap_98304.bin`) for zero-VRAM frequency-remapped `VocabTrim` (`rdna3_mmvq_q6k_vocab_lut`) | exact |
| `GGML_RDNA3_FUSE_DRAFT_Q8` | `1` (`0`) | 16 (4A) | Elides redundant `quantize_q8_1` after `rdna3_rms_norm_mul_q8_2048_exact` on `DFT_FWD` & `DFT_KV` | exact |
| `GGML_RDNA3_FUSE_DRAFT_TAIL` | `1` (`0`) | 16 (4A) | Fuses DFlash2 post-TopK gather/normalize/pack tail into `rdna3_dflash2_post_topk_pack_q6k` | exact |
| `GGML_RDNA3_FUSE_DRAFT_CONV_NORM` | `1` (`1`) | 17 (WS-4d) | Fuses `dflash2` `conv_k2 + ADD(res) + RMS_NORM + MUL + Q8_1_EXACT` (`-18` ops, `-47 µs` draft fwd) | exact |

---

## 2. Qwen3.8-27B + DFlash2 (`Waves 1–10`)

Exported automatically by [`scripts/run-server.sh`](../scripts/run-server.sh) (consolidated patch over upstream `e6d624b9a`).

| Flag | Value | Wave | What It Does | Parity |
|---|---:|---:|---|---|
| `GGML_RDNA3_DECODE` | `1` | base | Native RDNA3 decode flash-attention (`query <= 8`) | exact |
| `GGML_RDNA3_REUSE` | `3` | base | Shares quantized input across sibling projections (`q/k/v`, `gate/up`) | exact |
| `GGML_RDNA3_SWIGLU` / `_EXT` | `4` / `1` | base / 8 | Split-wave fused SwiGLU across 9 uniform & mixed quant pairs (57/64 FFN layers) | exact |
| `GGML_RDNA3_MERGE` | `1` | base | Cooperative split-K attention merge | exact |
| `GGML_RDNA3_PREFILL` / `_TUNED_PREFILL` / `_PREFILL_TAIL` | `12` / `1` / `1` | base / 7 | Tiled HIP `bulk_tile` prompt attention including partial tail batches (`nq >= 16`) | near-exact† |
| `GGML_RDNA3_CONV_CONCAT` / `_SUPER` | `3` / `1` | base / 5 | 4-in-1 GDN conv-state load + concat + rollback store + conv1d/SiLU/QK-norm | exact |
| `GGML_RDNA3_RMS_WAVE` / `_SOFTPLUS_GATE` | `1` / `2` | base | Wave32 weighted RMSNorm & fused GDN softplus gate | exact |
| `LLAMA_SHARE_RS_SLOTS` | `1` | base | Shared rollback-slot index for all recurrent layers (`-141` launches/cycle) | exact |
| `GGML_RDNA3_ACT_CACHE` | `1` | 1 | Graph-wide HIP-Graph-safe cache (`Q8_1` / `IQ4` / `Q8KPanel32`) | exact |
| `GGML_RDNA3_ADD_RMS` | `2` | 1 | Fused residual-add + RMSNorm + panel emission | exact |
| `GGML_RDNA3_CONV_NORM` / `_GDN_AB` / `_GLU_Q8` | `1` | 1 | Fused SSM conv+L2-norm, GDN α/β projections, GLU+Q8 | exact |
| `GGML_RDNA3_GDN_OUT` / `_ATTN_FUSE` / `_ROWWAVE_EXT` | `1` | 4 | GDN output norm+gate+Q8, attention FWHT-64+gate+Q8, extended `rowwave` | exact |
| `GGML_RDNA3_GDN_STATE` / `_QK_FUSE` | `1` | 5 | Direct GDN state read (`-144 MB/step`), fused QK-norm+mRoPE+FWHT-256 | exact |
| `GGML_RDNA3_DECODE_ONCE` / `_K_PANEL` | `31` / `1` | 6 | Decode-once `Q4_K`/`Q5_K`/`Q6_K`/`IQ3_S`/`IQ3_XXS` MatVecs + `Q8KPanel32` | exact |
| `GGML_RDNA3_PANEL_OPT` / `_IQ3_PANEL` | `2` / `1` | 6 / 8 | Pipelined `IQ4_XS` `dot_v8` + LDS `iq3s_grid` branchless sign-negation | exact |
| `GGML_RDNA3_SCORE` | `5` | 7 | Tuned Q·K score path in decode attention | exact |
| `LLAMA_DFLASH_VOCAB_TRIM` / `_SKIP_ANCHOR` | `98304` / `1` | 10 | Trims DFlash2 draft LM head (2.36× faster) + anchor-column skip | exact |

### Qwen3.8 Exact ↔ Fast Switch (`EXACT=1` in `scripts/run-server.sh`)

| Flag | Wave 10 Fast | Strict 0-ULP (`EXACT=1`) |
|---|---|---|
| `GGML_RDNA3_ATTN_V7` | `7` (Zero-V-Load tile skipping, $2^{-14}$ threshold) | `5` (non-temporal KV loads, zero skip) or `1` (plain loads) |
| `GGML_RDNA3_GDN_SCAN` | `1` (Wave32 coalesced `float4` scan, `~1.8e-7` err) | `0` (stock GDN scan) |

*†Prefill attention changes reduction order vs stock FlashAttention; every 384-token greedy comparison still matched bit-for-bit.*

---

## 3. Inkling-2-Mini (`Wave 9`)

Uses the Wave 1–9 attention and runtime flags above plus CLI speculative chaining:
```bash
--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 4
```

---

## 4. Debug, Opt-In & Deprecated / Non-Default Flags

| Flag | Default | Purpose / Status |
|---|---:|---|
| `GGML_RDNA3_FUSION_STATS` | `0` | Logs per-kernel fusion hit counts to `stderr` for verification |
| `SPEC_TIMING_FILE` | unset | Writes unprofiled 7-phase per-step JSON/log trace (requires `-DLLAMA_SPEC_TIMING_TRACE=ON`) |
| `GGML_RDNA3_MAPPED_H2D` | `0` | Opt-in zero-copy `hipHostMallocMapped \| WriteCombined` H2D scatter (`-7 MiB` VRAM, but `+39 µs` med / `+553 µs` P95 unprofiled vs SDMA burst — keep `0`) |
| `GGML_RDNA3_FUSE_MMVQ_SCALE` | `0` | Disabled on Qwen4 Wave 13+: fused MMVQ+scale increases VGPR pressure and regresses decode |
| `GGML_RDNA3_WMMA_STRICT_ISOLATION` | `0` | Opt-in (`#86`): compile-time strict 2-pass WMMA mixed-visibility isolation (`-12..18 ms/chunk` when `0`) |
| `GGML_RDNA3_MMQ_FEW_Q8_0` | `0` | Opt-in `Q8_0` in `mmq-few-wmma` (slower than `mul_mat_vec_q` at `B=4` in A/B test; keep `0`) |
| `GGML_RDNA3_IQ3_LDS_LUT` | `1` | Enables L0/register-reused fast IQ3 decode dot (`rdna3_vec_dot_iq3_*_q8_1_u`) |
| `GGML_RDNA3_UPSTREAM_GDN_FUSE` | `0` | Opt-in Wave 25 upstream GDN prologue fusion (`slower on gfx1100`: `12.24` vs `11.94–12.03 ms/step`; keep `0` for Wave 20A NT-load GDN) |
| `GGML_RDNA3_QSA_UPSTREAM_ROWS` | `0` | Opt-in Wave 25 upstream QSA `top_k_rows` (`fattn.cu:775` restricts `kv_rows` to NVIDIA Turing+; keep `0` for Wave 18 GQA=8) |
| `GGML_RDNA3_PROJECTION`, `GGML_RDNA3_IQ4_PANEL`, `GGML_RDNA3_MMQ_FUSE` | `0` | Superseded / non-winning early Wave 1–6 screens |
