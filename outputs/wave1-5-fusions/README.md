# Waves 1–5 RDNA 3 (`gfx1100`) Decode Fusions & Activation Caching

Layered on top of the combined `llm-hip-64` baseline (`context-tuned-v2` + `attention` + `conv-concat` + `shared-slots` targeting `llama.cpp` commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`), these five waves of custom HIP wave32 kernels eliminate ~25% of all GPU launches per speculative decode cycle, remove 144 MB/step of recurrent state copies, and push **Qwen3.8-27B-UD-IQ4_XS + DFlash2-Q4_K_M** decode speed by **+8.2% to +8.4%** at 10K context and **+6.25%** at 54K context — with **100% bit-exact fidelity**.

## Verification
- **Bit-exact logprobs**: `128/128` exact tokens, `max|Δlogprob| = 0.000000`, `mean|Δlogprob| = 0.000000` vs `llm-hip-64` control.
- **Exact output hashes**: All counterbalanced 10K and 54K benchmark runs produce identical SHA-256 outputs (`155cc01385d9b815`, `e8501a40c5282f82`, `4980be687f1e9267`, `f8205de051c9692e`).
- **HIP Graphs enabled**: All speed measurements run with HIP graphs ON in counterbalanced A/B/C/C/B/A order on the same binary, toggling only opt-in `GGML_RDNA3_*` environment variables.

## Counterbalanced Benchmark Results (`n_predict=384`, HIP Graphs ON)

| Build | 10K Prefill | 10K Cold Copy Decode | 10K Cached Copy Decode | 10K Cached Code Decode | 54K Code Decode |
|---|---:|---:|---:|---:|---:|
| **Control (`llm-hip-64`)** | 926.73 tok/s | 89.58 tok/s | 84.09 tok/s | 71.35 tok/s | 67.85 tok/s |
| **Wave 3** | 926.48 tok/s | 93.61 tok/s (+4.43%) | 87.67 tok/s (+4.59%) | 74.50 tok/s (+4.35%) | 69.47 tok/s (+4.12%) |
| **Wave 4** | 927.83 tok/s | 94.38 tok/s (+5.36%) | 88.72 tok/s (+5.52%) | 75.42 tok/s (+5.70%) | 71.25 tok/s (+5.18%) |
| **Wave 5** | **931.20 tok/s** | **97.04 tok/s (+8.33%)** | **90.96 tok/s (+8.17%)** | **77.31 tok/s (+8.35%)** | **72.09 tok/s (+6.25%)** |

Raw measurements: [`wave1-results.json`](wave1-results.json), [`wave2-results.json`](wave2-results.json), [`wave3-results.json`](wave3-results.json), [`wave4-results.json`](wave4-results.json), [`wave5-results.json`](wave5-results.json).

## Custom Kernels & Opt-In Environment Variables

### Waves 1–3
- `GGML_RDNA3_ACT_CACHE=1` — Graph-wide fixed-address 16-slot × 256 KiB (4 MiB) HIP-Graph-safe `Q8_1` and `IQ4_panel` activation cache with automatic range invalidation on writes.
- `GGML_RDNA3_ADD_RMS=2` — Fused `Residual Add + Weighted RMSNorm` (`add-rms.cuh`) with direct register-to-cache `Q8_1` / `IQ4_panel` emission.
- `GGML_RDNA3_CONV_NORM=1` — Fused `SSM Conv1d + SiLU + Q/K L2-Norm` (`conv-norm.cuh`) matching `rms_norm_f32<32>` float4 reduction order.
- `GGML_RDNA3_GDN_AB=1` — Fused `in_proj_a (Q8_0) + softplus_gate + in_proj_b (Q8_0) + sigmoid` (`gdn-ab.cuh`) in 1 zero-LDS wave32 kernel (`96 × 32`).
- `GGML_RDNA3_GLU_Q8=1` — Fused `SiLU/Sigmoid * up` + direct `Q8_1` / `IQ4_panel` cache emission (`glu-q8.cuh`) for GDN/Attention output gates and non-`IQ4_XS` FFN SwiGLU layers.

### Wave 4
- `GGML_RDNA3_GDN_OUT=1` — Zero-LDS wave32 fusion of GDN output weighted RMSNorm + SiLU gate + direct `Q8_1` / `IQ4_panel` emission (`gdn-out.cuh`), reordering independent `W_z` before the norm (eliminates 48 `rms_norm<32>` launches/step).
- `GGML_RDNA3_ATTN_FUSE=1` — Three attention-layer fusions (`attn-fuse.cuh`):
  - Wave32-parallel `Q5_0` / `Q4_0` KV-cache quantizer replacing `grid=(1,1,1)` serial `k_set_rows_quant` (bit-exact `__ballot` + `__ffsll` tie-breaking).
  - Fused `FWHT<256> + SET_ROWS(Q5_0)` for K cache writes directly from wave32 registers.
  - Fused Attention-Out `FWHT<64> + strided gate read from Qcur_full + sigmoid*mul + Q8_1/IQ4_panel` (3 launches → 1, eliminating `cpy_scalar`).
- `GGML_RDNA3_ROWWAVE_EXT=1` — Extends `rowwave` down to `rows >= 1024` (`Wk`, `Wv`) and adds `IQ2_S`, `Q6_K`, `IQ2_XS`, `Q3_K`, and `IQ4_NL`.

### Wave 5
- `GGML_RDNA3_GDN_STATE=1` — Direct GPU-side read of GDN recurrent state `S` via `s_copy[0]` inside `gated_delta_net_cuda` (HIP-Graph safe), eliminating 48 `k_get_rows_float_vec` launches and 144 MB/step of HBM copy.
- `GGML_RDNA3_CONV_SUPER=1` — 4-in-1 GDN conv-state super-fusion (`conv-super.cuh`) collapsing `GET_ROWS(conv_state) + conv_concat + SET_ROWS(rollback windows) + ssm_conv_silu_qk_norm` into 1 launch via a two-pass pre-scan that recognizes elided `GDN_STATE` buffers.
- `GGML_RDNA3_QK_FUSE=1` — Single wave32-per-head fusion (`qk-fuse.cuh`) of `RMSNorm<256> + Weight + mRoPE + FWHT<256>` for Q (3 launches → 1) and `+ SET_ROWS(Q5_0)` for K (4 original launches → 1).

## Steady-State Decode GPU Profile (Wave 5)
From [`wave5-events.txt.gz`](wave5-events.txt.gz) (excluding initial prompt prefill, `14,592` launches / `449.66 ms`):

| Share | Time | Launches | Component |
|---:|---:|---:|---|
| **39.2%** | 176.37 ms | 2,414 | `rowwave` MatVec (`Q4_K`/`Q5_K`/`IQ3`/`IQ2`/`Q6_K`/LM head) |
| **22.4%** | 100.71 ms | 1,881 | `act_panel` `IQ4_XS` MatVec |
| **12.2%** | 54.94 ms | 341 | Fused `IQ4_XS` SwiGLU (`rdna_ffn::fused_iq4_swiglu`) |
| **4.8%** | 21.72 ms | 2,209 | Norms (`add_weighted_rms`, `gdn_out`, remaining `rms_norm`) |
| **3.2%** | 14.47 ms | 1,678 | Other (DFlash elementwise `mul`/`add`/`repeat`/`pad`, sampling) |
| **3.0%** | 13.71 ms | 271 | Stock MatVec fallbacks (`cols=1`, `Q2_K`, DFlash) |
| **2.9%** | 12.82 ms | 1,204 | RoPE / FWHT / `qk_norm_mrope_fwht256` / `attn_out_fwht64_gate_q8` |
| **2.8%** | 12.56 ms | 554 | Gated DeltaNet recurrence scan |
| **2.5%** | 11.03 ms | 1,303 | Activation Quantize / Gate+Quant |
| **2.4%** | 10.76 ms | 912 | Full Attention (short-context; grows to ~10–15% at 54K–64K) |
| **1.9%** | 8.44 ms | 554 | GDN `alpha`/`beta` projections + gates (`rdna_gdn_ab`) |
| **1.4%** | 6.28 ms | 717 | Copies / Gathers / Scatters / KV-write (down from 6.7% in Wave 3) |
| **1.3%** | 5.84 ms | 554 | GDN Conv1d Super-Fusion (`gdn_conv_super_kernel`) |

Quantized weight MatVecs now account for **76.8%** of steady-state decode GPU time.

## Reproduction
Apply [`wave1-5-full-from-upstream.patch`](wave1-5-full-from-upstream.patch) on top of `llama.cpp` commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` (or [`wave1-5-over-llm-hip-64.patch`](wave1-5-over-llm-hip-64.patch) on top of the `llm-hip-64` combined baseline), build with `-DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGGML_CUDA_FA_QUANTS="f16-f16;q5_0-q4_0"`, and enable:

```sh
export GGML_RDNA3_DECODE=1 GGML_RDNA3_REUSE=3 GGML_RDNA3_SWIGLU=4 GGML_RDNA3_MERGE=1 \
       GGML_RDNA3_PREFILL=12 GGML_RDNA3_TUNED_PREFILL=1 GGML_RDNA3_CONV_CONCAT=3 \
       GGML_RDNA3_RMS_WAVE=1 GGML_RDNA3_SOFTPLUS_GATE=2 LLAMA_SHARE_RS_SLOTS=1 \
       GGML_RDNA3_ACT_CACHE=1 GGML_RDNA3_ADD_RMS=2 GGML_RDNA3_CONV_NORM=1 \
       GGML_RDNA3_GDN_AB=1 GGML_RDNA3_GLU_Q8=1 GGML_RDNA3_GDN_OUT=1 \
       GGML_RDNA3_ATTN_FUSE=1 GGML_RDNA3_ROWWAVE_EXT=1 GGML_RDNA3_GDN_STATE=1 \
       GGML_RDNA3_CONV_SUPER=1 GGML_RDNA3_QK_FUSE=1
```
