# Environment flag reference

Every custom kernel is **opt-in**: with no `GGML_RDNA3_*` variable set, the patched binary takes the stock
llama.cpp code paths. [`scripts/run-server.sh`](../scripts/run-server.sh) exports the full recommended set below
(without overriding anything you exported yourself). All flags are read once at startup.

"Exact" = bit-identical output to the previous path (0 ULP) on every tested workload. "Near-exact" = FP32
summation order changes; measured error is ~1e-7 relative and greedy output can differ on near-ties.

## Recommended set (what `run-server.sh` uses)

| Flag | Value | Wave | What it does | Exactness |
|---|---|---|---|---|
| `GGML_RDNA3_DECODE` | `1` | base | Native RDNA3 decode flash-attention (query ≤ 8 tokens) | exact |
| `GGML_RDNA3_REUSE` | `3` | base | Shares the quantized input between sibling projections (q/k/v, gate/up) | exact |
| `GGML_RDNA3_SWIGLU` | `4` | base | Fused IQ4_XS gate+up+SwiGLU kernel (mode 4 = split-wave variant) | exact |
| `GGML_RDNA3_MERGE` | `1` | base | Cooperative split-K attention merge | exact |
| `GGML_RDNA3_PREFILL` | `12` | base | Tiled HIP prompt attention (`bulk_tile`) for ≥ 512-token micro-batches | exact vs. flag off† |
| `GGML_RDNA3_TUNED_PREFILL` | `1` | base | Tuned `bulk_tile<false,false,true>` variant | see † |
| `GGML_RDNA3_PREFILL_TAIL` | `1` | 7 | Extends `bulk_tile` to partial tail batches (`nq ≥ 16`) | see † |
| `GGML_RDNA3_CONV_CONCAT` | `3` | base | Fused conv-state concat for GDN layers | exact |
| `GGML_RDNA3_RMS_WAVE` | `1` | base | Wave32 weighted RMSNorm | exact |
| `GGML_RDNA3_SOFTPLUS_GATE` | `2` | base | Fused softplus gate for the GDN state-space gate | exact |
| `LLAMA_SHARE_RS_SLOTS` | `1` | base | One shared rollback-slot index for all recurrent layers (−141 launches/cycle) | exact |
| `GGML_RDNA3_ACT_CACHE` | `1` | 1 | Graph-wide HIP-Graph-safe cache of quantized activations (Q8_1 / IQ4 panel / Q8K panel) | exact |
| `GGML_RDNA3_ADD_RMS` | `2` | 1 | Fused residual-add + RMSNorm + quantize (mode 2 also emits panels) | exact |
| `GGML_RDNA3_CONV_NORM` | `1` | 1 | Fused SSM conv1d + SiLU + Q/K L2-norm | exact |
| `GGML_RDNA3_GDN_AB` | `1` | 1 | Fused GDN alpha/beta projections + gate | exact |
| `GGML_RDNA3_GLU_Q8` | `1` | 1 | GLU/SwiGLU output quantized in the same kernel | exact |
| `GGML_RDNA3_GDN_OUT` | `1` | 4 | GDN output RMSNorm + SiLU gate + quantize | exact |
| `GGML_RDNA3_ATTN_FUSE` | `1` | 4 | Attention-out FWHT<64> + strided gate + quantize | exact |
| `GGML_RDNA3_ROWWAVE_EXT` | `1` | 4 | Extra quant types in the `rowwave` MatVec path | exact |
| `GGML_RDNA3_GDN_STATE` | `1` | 5 | Reads recurrent state directly (removes 144 MB/step of copies) | exact |
| `GGML_RDNA3_CONV_SUPER` | `1` | 5 | 4-in-1 conv-state load + concat + rollback store + conv1d/SiLU/QK-norm | exact |
| `GGML_RDNA3_QK_FUSE` | `1` | 5 | QK RMSNorm + mRoPE + FWHT<256> | exact |
| `GGML_RDNA3_DECODE_ONCE` | `31` | 6 | Decode-once Q4_K/Q5_K/Q6_K/IQ3_S/IQ3_XXS MatVecs (bitmask: 1=Q4_K 2=Q5_K 4=Q6_K 8=IQ3_S 16=IQ3_XXS; LM-head Q5_K via bit 5) | exact |
| `GGML_RDNA3_K_PANEL` | `1` | 6 | Coalesced `Q8KPanel32` activation layout emitted inline by producers | exact |
| `GGML_RDNA3_PANEL_OPT` | `2` | 6/8B | `1`: software-pipelined IQ4_XS `down_proj`; `2`: also vectorized `dot_v8` for all k=5120 IQ4_XS MatVecs | exact |
| `GGML_RDNA3_SCORE` | `5` | 7 | Tuned Q·K score path in decode attention | exact |
| `GGML_RDNA3_IQ3_PANEL` | `1` | 8A | LDS `iq3s_grid` + branchless sign-negation IQ3_S MatVec | exact |
| `GGML_RDNA3_SWIGLU_EXT` | `1` | 8A/8B | Split-wave fused SwiGLU for 9 uniform/mixed quant pairs (57/64 FFN layers) | exact |
| `LLAMA_DFLASH_VOCAB_TRIM` | `98304` | 10 | Trims DFlash2 draft LM head vocabulary for 2.36× faster draft head | exact |
| `LLAMA_DFLASH_SKIP_ANCHOR` | `1` | 10 | Anchor-column skip in DFlash2 speculative verification | exact |
| `LLAMA_SHARE_DRAFT_SCRATCH` | `1` | 11 | Ref-counted shared compute `vbuffer` between target & drafter (`−174…−463 MiB`, default `1`) | exact |
| `GGML_RDNA3_FUSE_MMVQ_SCALE` | `1` | 12 | Fuses `{MUL_MAT(quantized, ncols=1..4), SCALE}` into `mul_mat_vec_q` (`+1.95%` @ 58K, default `1`) | exact |
| `GGML_RDNA3_FUSE_SHGATE` | `1` | 12 | Fuses `{MUL_MAT(F32, ne01=1, ne11<=8), SIGMOID}` into `rdna3_shgate_sigmoid_f32` (`+2.96%` @ `d=0`, default `1`) | exact |
| `GGML_RDNA3_ROCBLAS_TUNE` | `1` | 12 | Per-shape `rocBLAS 5.8.0` Tensile solution lookup table for 44 Qwen4 `F16`/`BF16` GEMMs (`+3.74%` `pp2048`, default `1`) | exact (`PARITY_EXACT`) |
| `GGML_RDNA3_QSA_ROWS` | `1` | 12 | Register-resident 4-head `QSAROWS` scorer (`NQ=1..4`) in `lightning-indexer.cu` (`+1.63%` `tg64 @ 58K`, default `1`) | exact (`PARITY_EXACT`) |
| `GGML_RDNA3_DFLASH2_VOCAB_TRIM` | `98304` | 14 | Zero-copy `output.weight` slice for DFlash2 draft LM head (skips 252 MiB/step on Qwen4) | exact |
| `GGML_RDNA3_STAGED_H2D` | `1` | 15 | 4-slot pinned `hipHostMalloc` staging + in-graph `rdna3_batched_d2d_copy` (`29→3` H2D calls/step, default `1`) | exact |
| `GGML_RDNA3_GPU_ARGMAX` | `1` | 15 | 2-stage deterministic `float4` on-GPU greedy argmax (`3.97 MB→16 B` target D2H, default `1`) | exact |
| `GGML_RDNA3_FUSE_HC_SCALE_SILU` | `1` | 15 | Fuses HC `SCALE + [VIEW] + SILU + Q8_1` (`rdna3_scale_silu_q8_256`, 81 sites/step, default `1`) | exact |
| `GGML_RDNA3_FUSE_GDN_CONV` | `1` | 15 | Fuses GDN `SSM_CONV + SILU + Q/K L2-norm` (`rdna3_gdn_conv_silu_l2norm_128`, 30 sites/step, default `1`) | exact |
| `GGML_RDNA3_FUSE_GDN_GATES` | `1` | 15 | Fuses GDN `ADD + SOFTPLUS + MUL` + `SIGMOID(beta)` (`rdna3_gdn_decay_gates_f32`, 30 sites/step, default `1`) | exact |
| `GGML_RDNA3_FUSE_GDN_NORM_GATE` | `1` | 15 | Fuses post-GDN `RMS_NORM + MUL + SIGMOID + MUL + Q8_1` (`rdna3_gdn_norm_sigmoid_q8_128`, 30 sites/step, default `1`) | exact |
| `GGML_RDNA3_FUSE_ATTN_FWHT_GATE` | `1` | 15 | Fuses QSA `FWHT-64 + strided gate SIGMOID + MUL + Q8_1` (`rdna3_attn_fwht64_sigmoid_mul_q8`, 10 sites/step, default `1`) | exact |
| `GGML_RDNA3_FUSE_ROPE_FWHT` | `1` | 15 | Fuses QSA `RMS_NORM + MUL + mRoPE + FWHT-256` (`rdna3_rms_norm_mul_rope_fwht256_f32`, 20 sites/step, default `1`) | exact |
| `GGML_RDNA3_FAST_TOPK` | `1` | 15 | 2-stage single-pass block Top-K replacing 10-launch radix Top-K for `dflash2` (`k<=32`, default `1`) | exact |
| `GGML_RDNA3_FUSE_SWIGLU_Q8` | `1` | 15 | Fuses `SWIGLU + Q8_1` cache emission for shared experts & drafter (45 sites/step, default `1`) | exact |
| `GGML_RDNA3_FUSION_STATS` | `0` | 15 | Logs fusion hit counts per kernel name to `stderr` for verification | debug |
| `SPEC_TIMING_FILE` | unset | 15 | Output path for Phase 0 7-phase unprofiled trace (requires `-DLLAMA_SPEC_TIMING_TRACE=ON` build) | debug |

† Prefill attention order differs from the stock FlashAttention kernel; every end-to-end comparison in this repo
still produced identical 384-token greedy outputs (see [BENCHMARKING.md](BENCHMARKING.md)).

## The exact ↔ fast switch

| Flag | Fast (default in `run-server.sh`) | Strict 0-ULP (`EXACT=1`) |
|---|---|---|
| `GGML_RDNA3_ATTN_V7` | `5` — v7 decode attention + non-temporal K/V loads + wave-quantized `tps=20` | `1` — v7 decode attention, plain loads (`4` = reference-order variant, slowest) |
| `GGML_RDNA3_GDN_SCAN` | `1` — Wave32 coalesced float4 GDN decode scan (−40 % isolated; err ≈ 1.8e-7) | `0` — stock GDN scan |

In our Wave 8B runs the fast mode was within run-to-run noise of exact mode end to end on coding prompts
(acceptance counts differ slightly because FP32 rounding changes a few draft decisions) and ~1 % faster on
128K exact copy. If you need reproducible outputs across builds, use `EXACT=1`.

## Experimental / not in the recommended set

| Flag | Notes |
|---|---|
| `GGML_RDNA3_PROJECTION`, `GGML_RDNA3_IQ4_PANEL` | Earlier projection-pair / IQ4 activation-panel experiments, superseded by `ACT_CACHE` + `PANEL_OPT` |
| `GGML_RDNA3_MMQ_FUSE` | Fused MMQ gate/up for prompt processing; not a win in our tests |
| `GGML_RDNA3_PREFILL` = `3`, `5`, `17`, `18` | Alternative prefill attention schedulers (cooperative / bulk-tile storage variants) |
| `GGML_RDNA3_ATTN_V7` = `2`, `3` | Attention ablations used in Wave 7 development |

## Micro-batch size

The tuned prefill kernels were benchmarked at `-ub 512` for 64K and `-ub 256` for 128K. Other sizes work but
are untested; at 128K, `-ub 512` costs extra VRAM and previously dropped a few coding answers in our quality
suite (see [`outputs/hip-prefill`](../outputs/hip-prefill/README.md)).
