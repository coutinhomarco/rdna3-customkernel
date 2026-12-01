# Qwen 3.6 35B-A3B + DFlash2 Baseline & GPU Profile (RX 7900 XT, 64K Context)

- **Branch:** `rdna3-qwen36-moe` (at `9bfcf7819`)
- **Target Model:** `/home/marco/Downloads/Qwen3.6-35B-A3B-UD-IQ3_S.gguf` (`qwen35moe`, 40 main layers [30 GDN + 10 Full Attn] + 1 MTP, `d_model=2048`, 256 routed experts [8 active, `d_ff=512`] + 1 shared expert [`d_ff=512`])
- **Draft Model:** `/home/marco/llama-benchmarks/models/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf` (`draft-dflash2`, `n_max=4`)
- **Context & KV Cache:** `-c 65536 -np 1 -b 512 -ub 512 -fa on -ctk q5_0 -ctv q4_0` (draft `q5_0`/`q4_0`)
- **VRAM Used (64K):** **17,159 MiB / 20,464 MiB** (~3,305 MiB free headroom)

## 1. Benchmark Comparison (`quick-bench.py --task both -n 384 --repeats 3`)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc | Coding SHA-256[:16] |
|---|---:|---:|---:|---:|---|
| **Baseline A: Stock HIP** (flags off) | **146.37** (143.34–161.14) | 266/464 | **205.90** (205.47–209.31) | 305/312 | `b49227c1211696a9,c5c79c9fefb7060a,d05f63ebaf942f34` |
| **Baseline B: Waves 1–9 (`EXACT=1`)** | **152.84** (148.74–169.46) | 266/464 | **215.49** (214.45–218.05) | 305/312 | `b49227c1211696a9,c5c79c9fefb7060a,d05f63ebaf942f34` (exact match) |
| **Baseline B: Waves 1–9 (`EXACT=0`)** | **154.31** (148.02–159.16) | 261/485 | **211.36** (210.80–218.51) | 220/236 | `61ac62f149c33d3e,7521b744e8c0fa4d,8471bd06ea62817f` |

## 2. Per-Op GPU Kernel Profile (`EXACT=0`, `GGML_CUDA_DISABLE_GRAPHS=1`, 16,384 launches = 327.702 ms)

### By Kernel Family
- **Other kernels (dominated by `mul_mat_q` MoE + `mm_ids_helper` + `dequantize_block_q6_K` + `mul_mat_vec_f`):** 180.73 ms (55.2%)
- **Quantized weight matvec:** 45.09 ms (13.8%) — `Q6_K`: 28.65 ms, `IQ4_XS`: 10.49 ms, `Q4_K`: 3.01 ms, `IQ2_S`: 2.26 ms, `Q8_0`: 0.65 ms
- **Elementwise binary ops:** 18.50 ms (5.6%)
- **Activations & scaling:** 17.83 ms (5.4%)
- **GDN & state-space conv:** 17.45 ms (5.3%)
- **Row gathers/scatters/copies/concat:** 15.80 ms (4.8%)
- **RMSNorm:** 14.59 ms (4.5%)
- **Q8 activation quantization:** 9.59 ms (2.9%)
- **Other attention:** 7.16 ms (2.2%)
- **Draft top-k:** 0.96 ms (0.3%)

### Top 25 Individual Kernels
| ms | Share | Calls | us/call | Grid | Block | Symbol |
|---:|---:|---:|---:|---|---|---|
| 42.626 | 13.0% | 78 | 546.5 | 8,480,1 | 32,4,1 | `mul_mat_q<IQ2_S, 16, ...>` (prefill MoE gate/up) |
| 32.357 | 9.9% | 454 | 71.3 | 8,259,1 | 32,4,1 | `mul_mat_q<IQ2_S, 16, ...>` (decode cols=5 MoE gate/up!) |
| 18.707 | 5.7% | 37 | 505.6 | 32,480,1 | 32,4,1 | `mul_mat_q<IQ4_XS, 16, ...>` (prefill MoE down) |
| 10.975 | 3.3% | 1 | 10974.7 | 4,32,1 | 32,4,1 | `mul_mat_q<Q4_K, 128, ...>` |
| 9.785 | 3.0% | 1 | 9784.9 | 4,128,1 | 32,4,1 | `mul_mat_q<Q8_0, 128, ...>` |
| 9.175 | 2.8% | 30 | 305.8 | 32,1,8 | 32,4,1 | `gated_delta_net_cuda<128, 0, 1, 4>` (prefill GDN) |
| 9.005 | 2.7% | 217 | 41.5 | 1024,8,1 | 32,5,1 | `mul_mat_vec_q_moe<IQ4_XS, 2, 0>` |
| 8.633 | 2.6% | 596 | 14.5 | 256,1,1 | 32,1,1 | `mm_ids_helper<8>` |
| 6.768 | 2.1% | 11 | 615.3 | 248320,1,1 | 32,1,1 | `mul_mat_vec_q<Q6_K, 5>` (LM head) |
| 6.715 | 2.0% | 228 | 29.5 | 8192,1,1 | 32,1,1 | `mul_mat_vec_q<Q6_K, 5>` (`attn_qkv` / `attn_q`) |
| 5.584 | 1.7% | 234 | 23.9 | 8192,1,1 | 256,1,1 | `concat_non_cont` |
| 5.518 | 1.7% | 560 | 9.9 | 512,1,1 | 32,1,1 | `mul_mat_vec_q<Q6_K, 5>` (`attn_k/v` / shared exp) |
| 5.123 | 1.6% | 239 | 21.4 | 256,1,1 | 128,1,1 | `rdna_decode_once::project_q6_K<5,4,2>` |
| 5.064 | 1.5% | 204 | 24.8 | 32,1,4 | 32,8,1 | `gated_delta_net_rdna3_w32` |
| 4.860 | 1.5% | 553 | 8.8 | 5,1,1 | 512,1,1 | `rms_norm_f32<512>` |
| 4.411 | 1.3% | 589 | 7.5 | 8,5,1 | 256,1,1 | `quantize_q8_1` |
| 3.840 | 1.2% | 464 | 8.3 | 5,4,1 | 128,1,1 | `quantize_mmq_q8_1` |
| 3.598 | 1.1% | 272 | 13.2 | 1,1,1 | 32,8,1 | `topk_moe_cuda<256>` |
| 3.522 | 1.1% | 476 | 7.4 | 1,1,1 | 256,1,1 | `unary_op_kernel<op_sigmoid>` |
| 3.379 | 1.0% | 349 | 9.7 | 32,1,1 | 256,1,1 | `mul_mat_vec_f<f32, 5, 256>` (`ssm_alpha`/`beta`) |
| 3.307 | 1.0% | 174 | 19.0 | 4096,1,1 | 32,1,1 | `mul_mat_vec_q<Q6_K, 5>` (`attn_gate` / `ssm_out`) |
| 2.966 | 0.9% | 350 | 8.5 | 16,5,1 | 32,1,1 | `rms_norm_f32<32>` |
| 2.955 | 0.9% | 234 | 12.6 | 1,512,1 | 256,1,1 | `k_get_rows_float_vec` |
| 2.736 | 0.8% | 232 | 11.8 | 256,1,1 | 256,1,1 | `mul_mat_vec_f<f32, 5, 256>` (MoE router `ffn_gate_inp`) |
| 2.583 | 0.8% | 10 | 258.3 | 112,1,1 | 32,8,1 | `flash_attn_ext_f16<256,256,8,8>` |


---

## 3. Wave 1 Results (`Q6_K` at `k=2048/512`, `add_weighted_rms<2048>`, `rdna_rms<2048>`, `gdn_ab_f32`)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Baseline B: Waves 1–9 (`EXACT=1`)** | 152.84 (148.74–169.46) | 266/464 | 215.49 (214.45–218.05) | 305/312 |
| **Wave 1 (`EXACT=1`)** | **155.96** (151.70–161.51) | 263/475 | **215.11** (215.10–217.75) | 303/316 |
| **Baseline B: Waves 1–9 (`EXACT=0`)** | 154.31 (148.02–159.16) | 261/485 | 211.36 (210.80–218.51) | 220/236 |
| **Wave 1 (`EXACT=0`)** | **157.19** (154.70–160.18) | 267/460 | **219.55** (216.36–222.60) | 306/306 |

### Wave 1 Profile Highlights (`qwen36-wave1-events.txt`, 16,384 launches = 328.506 ms)
- **Wave 1 kernels active:**
  - `rdna_decode_once::project_q6_K` completely replaced stock `mul_mat_vec_q<Q6_K, 5>` (`40.22 ms` / `12.24%` across 1,897 calls).
  - `rdna_add_rms::add_weighted_rms<2048, true, false>` fired `302` times (`2.66 ms`), `rdna_rms::weighted_rms_2048` fired `407` times (`3.20 ms`).
  - `rdna_gdn_ab::gdn_ab_f32_kernel` fired `228` times (`3.43 ms`), replacing `ssm_alpha`/`beta` `mul_mat_vec_f` + `softplus` + `sigmoid`.
- **Dominant bottleneck for Wave 2 (MoE = >42% of GPU time):**
  - `mul_mat_q<IQ2_S, 16>` (`grid 8,259,1`, 590 calls): **77.285 ms (23.53%)**
  - `mul_mat_q<IQ4_XS, 16>` (`grid 32,480,1`, 37 calls): **19.004 ms (5.79%)**
  - `mul_mat_vec_q_moe<IQ4_XS, 2>` (282 calls): **11.561 ms (3.52%)**
  - `mm_ids_helper<8>` (658 calls): **9.051 ms (2.76%)**
  - `unary_gated_op_kernel<silu>` (670 calls): **6.591 ms (2.01%)**
  - `quantize_mmq_q8_1` (602 calls): **5.722 ms (1.74%)**
  - `moe_weighted_reduction_f32` (342 calls): **4.572 ms (1.39%)**
  - `topk_moe_cuda<256>` (341 calls): **4.462 ms (1.36%)**


---

## 4. Wave 2 Results (`GGML_RDNA3_MOE=1`: `moe_iq2_s_swiglu<2>` + `moe_iq4_xs_down_k512` + `MMVQ_MMID` batch=6 + `rdna3_cache` `MUL_MAT_ID`)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Baseline A: Stock HIP** | 146.37 (143.34–161.14) | 266/464 | 205.90 (205.47–209.31) | 305/312 |
| **Wave 1 (`EXACT=1`)** | 155.96 (151.70–161.51) | 263/475 | 215.11 (215.10–217.75) | 303/316 |
| **Wave 2 (`EXACT=1`)** | **190.06** (181.02–190.31) | 269/446 | **261.76** (251.78–263.55) | 306/306 |
| **Wave 1 (`EXACT=0`)** | 157.19 (154.70–160.18) | 267/460 | 219.55 (216.36–222.60) | 306/306 |
| **Wave 2 (`EXACT=0`)** | **185.61** (183.25–190.62) | 268/453 | **261.98** (261.27–262.88) | 248/264 |

### Wave 2 Profile Highlights (`qwen36-wave2-events.txt`, 16,384 launches = 320.956 ms)
- **Eliminated during decode:** `mul_mat_q<IQ2_S>` decode calls (`77.29 ms`) and `quantize_mmq_q8_1` (`5.72 ms`) completely disappeared.
- **`rdna_moe::moe_iq2_s_swiglu<2>`:** `21.131 ms (6.58%)` across `333` calls (`63.46 us/call`) — **~4.2x faster** than the unfused MMQ + SiLU path.
- **`rdna_moe::moe_iq4_xs_down_k512`:** `10.826 ms (3.37%)` across `317` calls (`34.15 us/call`).
- **Remaining top decode targets:** `project_q6_K` (`41.05 ms`, `12.79%`), `moe_iq2_s_swiglu` (`21.13 ms`), `moe_iq4_xs_down_k512` (`10.83 ms`), `quantize_q8_1` (`9.40 ms`), `concat_non_cont` (`6.74 ms`), `mul_mat_vec_f<f32>` (`6.41 ms`, router + shared expert gate), `topk_moe_cuda` (`5.08 ms`), `moe_weighted_reduction_f32` (`4.85 ms`), shared expert `silu`/`sigmoid`/`mul`/`add`.


---

## 5. Wave 3 Results (`Q6_K` `u32x2_b2` + LM Head `r=4` + `rows=512` `w=2`, `GGML_RDNA3_SHEXP=1` `q6_k_swiglu_q8`, `weighted_rms_2048<true>` inline `Q8_1`)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Baseline A: Stock HIP** | 146.37 (143.34–161.14) | 266/464 | 205.90 (205.47–209.31) | 305/312 |
| **Wave 2 (`EXACT=1`)** | 190.06 (181.02–190.31) | 269/446 | 261.76 (251.78–263.55) | 306/306 |
| **Wave 3 (`EXACT=1`)** | **178.30** (166.31–185.27) | 269/446 | **271.18** (262.16–271.73) | 306/306 |
| **Wave 2 (`EXACT=0`)** | 185.61 (183.25–190.62) | 268/453 | 261.98 (261.27–262.88) | 248/264 |
| **Wave 3 (`EXACT=0`)** | **188.74** (182.74–192.77) | 268/453 | **266.95** (266.85–267.18) | 248/264 |

### Wave 3 1-Cycle Profile (`qwen36-wave3-events.txt`, 1,529 launches = 22.051 ms median vs Wave 2's 1,701 launches = 23.360 ms)
- **Target pass:** `1,154` launches (`17.744 ms` median vs Wave 2 `18.913 ms`), **Draft pass:** `375` launches (`4.281 ms` median vs Wave 2 `4.447 ms`).
- **Kernel checks:**
  - `rdna_shexp::q6_k_swiglu_q8`: `39` calls/cycle (`0.674 ms`).
  - `rdna_decode_once::project_q6_K<5, 4, 4>` (LM head): `2` calls/cycle (`1.221 ms`).
  - `rdna_decode_once::project_q6_K<5, 2, 2>` (`rows=512`): `18` calls/cycle (`0.217 ms`).
  - `rdna_rms::weighted_rms_2048<true>`: `55` calls/cycle (`0.474 ms`).
  - `quantize_q8_1` in Target pass dropped from **121 → 41** calls/cycle (**−80 calls**, `0.916 ms → 0.326 ms`).


---

## 6. Wave 4 Results (`moe_iq2_s_swiglu_q8` [r=32 + inline Q8] + `shexp_gate_combine_2048` [5-in-1])

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Wave 3 (`EXACT=1`)** | 178.30 (166.31–185.27) | 269/446 | 271.18 (262.16–271.73) | 306/306 |
| **Wave 4 (`EXACT=1`)** | **182.15** (176.88–185.52) | 269/453 | **260.19** (255.73–261.13) | 306/306 |
| **Wave 3 (`EXACT=0`)** | 188.74 (182.74–192.77) | 268/453 | 266.95 (266.85–267.18) | 248/264 |
| **Wave 4 (`EXACT=0`)** | **177.50** (166.59–183.22) | 267/460 | **255.59** (254.83–256.01) | 303/319 |

### Wave 4 1-Cycle Profile Diagnosis (`qwen36-wave4-events.txt`, 1,370 launches = 22.232 ms median)
- **`shexp_gate_combine_2048` succeeded:** `40x / 0.320 ms`, eliminating `op_sigmoid` (`0x`), Target `op_add` (`40x -> 2x`), `op_mul`, and `ffn_gate_inp_shexp` (`-159` Target launches/cycle: `1,154 -> 995`).
- **Inline `Q8_1` in `moe_iq2_s_swiglu_q8` succeeded:** Target `quantize_q8_1` dropped `41x -> 2x` (`0.326 ms -> 0.016 ms`).
- **Regression culprit:** `moe_iq2_s_swiglu_q8` (`rows=32`, `grid=16,8,1` = `128` WGs across 84 CUs) took **`3.931 ms`** vs Wave 3's `moe_iq2_s_swiglu<2>` (`rows=2`, `grid=256,8,1` = `2,048` WGs) at **`2.401 ms`** (`+1.53 ms` from low WG concurrency / serial 8-pass loop).
- **Next fix (Wave 4B):** Keep `shexp_gate_combine_2048` and restore `moe_iq2_s_swiglu<2>` (2,048 WGs) to recover the full `~1.5 ms/cycle` net win.


---

## 7. Wave 4B Results (`moe_iq2_s_swiglu<2>` + `shexp_gate_combine_2048` + `rdna3_cache` `MUL_MAT_ID`)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Baseline A: Stock HIP** | 146.37 (143.34–161.14) | 266/464 | 205.90 (205.47–209.31) | 305/312 |
| **Wave 4B (`EXACT=1`)** | **197.47** (189.76–199.28) | 269/453 | **279.46** (274.64–279.93) | 306/306 |
| **Wave 4B (`EXACT=0`)** | **191.35** (179.34–197.91) | 267/460 | **272.41** (270.58–276.07) | 303/319 |

### Wave 4B 1-Cycle Profile (`qwen36-wave4b-events.txt`, 1,409 launches = 21.083 ms median)
- **Target pass:** `1,034` launches (`16.778 ms` median vs Wave 3 `17.744 ms`, Wave 2 `18.913 ms`).
- **Draft pass:** `375` launches (`4.298 ms` median).
- **Key kernels:** `moe_iq2_s_swiglu<2>` (`39x / 2.424 ms`), `shexp_gate_combine_2048` (`40x / 0.316 ms`), `quantize_q8_1` (`41x` Target + `8x` Draft = `49x / 0.386 ms`).


---

## 8. Wave 5 Results (`gdn-state` 32 heads + `conv-super` 8192 + `gdn-out` 32 heads)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Baseline A: Stock HIP** | 146.37 (143.34–161.14) | 266/464 | 205.90 (205.47–209.31) | 305/312 |
| **Wave 4B (`EXACT=1`)** | 197.47 (189.76–199.28) | 269/453 | 279.46 (274.64–279.93) | 306/306 |
| **Wave 5 (`EXACT=1`)** | **207.89** (199.87–211.05) | 269/453 | **292.00** (289.44–294.47) | 306/306 |
| **Wave 4B (`EXACT=0`)** | 191.35 (179.34–197.91) | 267/460 | 272.41 (270.58–276.07) | 303/319 |
| **Wave 5 (`EXACT=0`)** | **202.17** (189.44–208.90) | 267/460 | **288.58** (287.26–289.13) | 303/319 |

### Wave 5 1-Cycle Profile (`qwen36-wave5-events.txt`, 1,234 launches = 19.306 ms median)
- **Target pass:** `859` launches (`15.012 ms` median vs Wave 4B `16.778 ms`, Wave 2 `18.913 ms`).
- **Draft pass:** `375` launches (`4.283 ms` median).
- **GDN fusions active:** `gdn_conv_super_kernel` (`29x / 0.336 ms`), `k_get_rows_float_vec` (`0x`), `concat_non_cont` (`1x / 0.018 ms`), `gdn-state` direct-read active (`30x`). (`gdn_out_norm_silu_q8_kernel` stayed at `0x` — minor graph match miss on `qwen35moe` `build_norm_gated`.)


---

## 9. Wave 6 Results (`moe_iq4_xs_down_reduce_k512` + `moe_iq2_s_swiglu<4>` + `gdn_out` `GGML_OP_GLU` hook)

| Configuration | Coding median (min–max) | Coding Draft Acc | Copy median (min–max) | Copy Draft Acc |
|---|---:|---:|---:|---:|
| **Baseline A: Stock HIP** | 146.37 (143.34–161.14) | 266/464 | 205.90 (205.47–209.31) | 305/312 |
| **Wave 5 (`EXACT=1`)** | 207.89 (199.87–211.05) | 269/453 | 292.00 (289.44–294.47) | 306/306 |
| **Wave 6 (`EXACT=1`)** | **209.51** (207.67–215.96) | 266/464 | **287.42** (285.44–296.06) | 303/319 |
| **Wave 5 (`EXACT=0`)** | 202.17 (189.44–208.90) | 267/460 | 288.58 (287.26–289.13) | 303/319 |
| **Wave 6 (`EXACT=0`)** | **220.88** (207.25–224.64) | 272/440 | **292.52** (290.25–301.41) | 306/306 |

### Wave 6 1-Cycle Profile (`qwen36-wave6-events.txt`, 1,197 launches = 19.141 ms median)
- **Target pass:** `822` launches (`14.827 ms` median vs Wave 5 `15.012 ms`, Wave 2 `18.913 ms`).
- **Draft pass:** `375` launches (`4.289 ms` median).
- **`moe_iq4_xs_down_reduce_k512`:** `37x / 1.348 ms`, dropping `moe_weighted_reduction_f32` from **40x -> 3x** (`0.026 ms`).
- **`moe_iq2_s_swiglu<4>`:** `39x / 2.482 ms` (vs `<2>` at `2.424 ms`).
- **`gdn_out_norm_silu_q8_kernel`:** `0x` (`gated_quant_kernel` `30x / 0.274 ms` + `rms_norm_f32` `32x / 0.282 ms`).


---

## 10. Filled 60K Context (`58,115` tokens) Benchmark & Profile (Wave 6 `6ff06eecf`)

- **VRAM Used:** `16,863.8 MiB` (`16.469 GiB`) / `20,464 MiB`
- **Cold 58,115-token Prefill (`EXACT=0`):** **`2,170.61 tok/s`** (`26.77 s`)
- **Warm 60K Decode (`EXACT=0`, `n=384`, 3 repeats):** **`174.65 tok/s`** (min `168.57`, max `176.07`, draft accepted `286/384`)

### 60K Decode 1-Cycle Profile (`qwen36-60k-events.txt`, 1,197 launches = 26.181 ms median)
- **Target pass:** `822` launches (`21.655 ms` median), **Draft pass:** `375` launches (`4.515 ms` median)
- **#1 Bottleneck at 60K = Stock Attention + KV Dequant (`7.753 ms/cyc`, `35.8%` of Target pass!):**
  - `flash_attn_ext_f16<256, 256, 8, 8>`: **`5.296 ms/cyc` (`24.43%`)**, `10` calls
  - `dequantize_block_q5_0` (K cache -> FP16): **`1.610 ms/cyc` (`7.42%`)**, `10` calls
  - `dequantize_block_q4_0` (V cache -> FP16): **`0.602 ms/cyc` (`2.78%`)**, `10` calls
  - `flash_attn_stream_k_fixup_uniform`: **`0.245 ms/cyc` (`1.13%`)**, `10` calls
- **Root cause:** `decode.hip` / `decode-v7.cuh` is hardcoded to Qwen3.8's `24Q / 4KV` (`sharing=6`), so Qwen3.6's `16Q / 2KV` (`sharing=8`) fell back to stock `flash_attn_ext_f16` + FP16 KV dequant!


---

## 11. Wave 7 Results — Filled 60K Context (`58,115` tokens, `decode-v7` `16Q / 2KV`)

| Configuration | 60K Decode median (min–max) | Draft Acc | 1-Cycle GPU Time (Launches) |
|---|---:|---:|---|
| **Wave 6 (60K, `EXACT=0`, Stock FA)** | 174.65 (168.57–176.07) | 286/384 | 26.181 ms (1,197) |
| **Wave 7 (60K, `EXACT=1`, `decode-v7` `16Q/2KV`)** | **218.30** (217.15–221.51) | 289/374 | — |
| **Wave 7 (60K, `EXACT=0`, `decode-v7` `16Q/2KV`)** | **217.54** (216.94–219.18) | 288/378 | **21.054 ms** (1,187) |

### Wave 7 60K Profile (`qwen36-wave7-60k-events.txt`)
- **`attention_v7_d4<16, 2, 0, true, true>`:** `10` calls/cyc, **`2.556 ms/cyc`** + `cooperative_merge`: `20` calls/cyc, **`0.206 ms/cyc`** = **`2.762 ms/cyc`** (down from **`7.753 ms/cyc`** in Wave 6 = **−4.99 ms/cyc**!).
- **Target `flash_attn_ext_f16` + `dequantize_block_q5_0` + `dequantize_block_q4_0`:** **0×** on all 10 Target layers (only the 6 DFlash2 draft layers remain at `0.46 ms` total).


---

## 12. Wave 8 Results (Option 3: `gdn_out` `RESHAPE` Fix + `shexp_gate_combine_rms_2048` + `router_f32_2048_256`)

| Configuration | Short Coding | Short Copy | 60K Decode (`EXACT=0`) |
|---|---:|---:|---:|
| **Wave 8 (`EXACT=1`)** | 209.43 (205.1–214.4) | 285.15 (284.2–293.2) | — |
| **Wave 8 (`EXACT=0`)** | 217.46 (206.1–221.2) | 289.44 (288.4–295.8) | 215.17 (213.5–215.2) |

### Wave 8 Profile Diagnosis (`qwen36-wave8-events.txt`, 1,207 launches = 19.294 ms median)
- **`gdn_out_norm_silu_q8_kernel<32>` succeeded:** `30x / 0.2735 ms`, eliminating `gated_quant_kernel` (`0x`, down from `0.274 ms`) and Target `rms_norm_f32` (`32x -> 2x`, `0.282 ms -> 0.017 ms`) — saving **`~0.26 ms/cycle`**.
- **`router_f32_2048_256` regressed slightly:** `40x / 0.5463 ms` vs stock `mul_mat_vec_f` (`0.477 ms`, `+0.069 ms`).
- **`shexp_gate_combine_rms_2048`:** `0x` (pattern didn't match; `shexp_gate_combine_2048` ran `40x / 0.320 ms` + `weighted_rms_2048` `41x / 0.348 ms`).
- **Recommendation:** Keep the `gdn_out` `RESHAPE` fix and revert `router_f32_2048_256`.


---

## 13. Wave 9 Results — Option 2 (`GGML_RDNA3_Q6K_PANEL=1`: `Q8Q6KPanel32` + Double-Buffered Weight Prefetch)

| Configuration | Short Coding | Short Copy | 60K Decode (`EXACT=0`) |
|---|---:|---:|---:|
| **Wave 9 (`EXACT=1`, `Q6K_PANEL=1`)** | 206.29 (202.7–210.5) | 283.22 (282.5–290.7) | — |
| **Wave 9 (`EXACT=0`, `Q6K_PANEL=1`)** | 215.27 (203.4–219.8) | 286.19 (282.5–292.2) | 213.72 (210.0–214.9) |

### Wave 9 Profile Diagnosis (`qwen36-wave9-events.txt`, 1,219 launches = 19.662 ms median)
- **`project_q6_K_panel`:** `173x / 4.887 ms` (saved **`~0.24 ms/cycle`** vs `project_q6_K` at `~5.13 ms`).
- **`pack_q8_q6k_panel32`:** `52x / 0.393 ms` (mostly `ne01=512` `attn_k/v` & `shexp` projections that don't cache `kind=3` or `k=4096` `ssm_out`), which outweighed the `0.24 ms` kernel gain (`+0.15 ms` net).
- **Verdict:** Keep `GGML_RDNA3_Q6K_PANEL=0` (or revert Wave 9) — Wave 8 (`f5fbd18f8`) remains the fastest configuration.

## Free Config Sweep (Wave 8, f5fbd18f8)

Tested on `127.0.0.1:8089` with `EXACT=0` (`GGML_RDNA3_ATTN_V7=5 GGML_RDNA3_GDN_SCAN=1`), all Wave 1–8 flags enabled (`GGML_RDNA3_MOE=1 GGML_RDNA3_SHEXP=1`), target `Qwen3.6-35B-A3B-UD-IQ3_S.gguf`, `-c 65536 -ctk q5_0 -ctv q4_0`, 3 repeats of `-n 384`.

| Config | Draft + KV + NMAX | VRAM Used / Total (MiB) | Short `coding` (med / min / max, acc) | Short `copy` (med / min / max, acc) | Filled `60K` (med / min / max, acc) |
|---|---|---:|---|---|---|
| **0 (Baseline)** | `DFlash2-Q4_K_M`, `q5_0`/`q4_0`, `n-max 4` | 16869.83 / 20464.00 | **222.32** / 207.72 / 226.06 (272/440, 61.82%) | 293.70 / 291.63 / 303.27 (306/306, 100.00%) | 217.73 / 217.68 / 220.64 (288/378, 76.19%) |
| **1 (Draft KV `f16`)** | `DFlash2-Q4_K_M`, `f16`/`f16`, `n-max 4` | 16909.84 / 20464.00 | 209.17 / 207.93 / 222.23 (271/448, 60.49%) | **296.83** / 294.73 / **307.61** (306/306, 100.00%) | 218.98 / 217.49 / 218.98 (287/382, 75.13%) |
| **2 (`DFlash2-Q8_0` + `f16`)** | `DFlash2-Q8_0`, `f16`/`f16`, `n-max 4` | 17153.83 / 20464.00 | 219.14 / 212.75 / **233.63** (266/463, 57.45%) | 294.50 / 290.08 / 304.30 (306/306, 100.00%) | **219.37** / 218.73 / 220.51 (288/378, 76.19%) |
| **3 (`NMAX=5`)** | `DFlash2-Q4_K_M`, `q5_0`/`q4_0`, `n-max 5` | 16928.32 / 20464.00 | 183.26 / 182.09 / 183.85 (270/560, 48.21%) | 289.28 / 289.06 / 290.65 (258/280, 92.14%) | 201.38 / 201.04 / 202.65 (294/443, 66.37%) |
| **4 (`NMAX=6`)** | `DFlash2-Q4_K_M`, `q5_0`/`q4_0`, `n-max 6` | 16990.32 / 20464.00 | 174.81 / 163.67 / 185.14 (289/557, 51.89%) | 289.05 / 288.21 / 289.52 (328/328, 100.00%) | 197.29 / 196.34 / 197.95 (304/468, 64.96%) |

### Takeaways
- **`DFlash2-Q4_K_M` + `NMAX=4` remains the overall sweet spot.** Neither `f16` draft KV nor `DFlash2-Q8_0` improved acceptance rate (`60K` stayed at `75.1–76.2%`, `coding` at `57.5–61.8%`).
- **`f16` draft KV** costs only `+40 MiB` VRAM and slightly helps `copy` (`296.83` vs `293.70`, peak `307.61`) and `60K` (`218.98` vs `217.73` with `Q4_K_M`, `219.37` with `Q8_0`), making it essentially a wash / optional `+1–3 tok/s` tweak when VRAM is plentiful.
- **`NMAX=5` and `NMAX=6` both regress significantly** on `coding` (`183.26` / `174.81` vs `222.32`) and `60K` (`201.38` / `197.29` vs `217.73`) because acceptance drops (`48–52%` on coding, `65–66%` on 60K) and `cols=6` / `max_batch=7` hit custom-kernel batch guards — even on 100%-accepted `copy`, `NMAX=6` (`289.05`) did not beat `NMAX=4` (`293.70`). Not worth unlocking `cols=6` / `max_batch=7`.
