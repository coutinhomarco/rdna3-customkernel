# Waves 21–24 — `GSQ-RCO IQ3_S` Kernels, `IQ1_M` Fused MMQ, LDS-Only Barriers & `256K + GPU Vision` (`gfx1100`)

**Hardware:** AMD Radeon RX 7900 XT (20 GiB GDDR6, 84 CUs / 42 WGPs, 80 MiB IC, Wave32, ROCm/HIP 7.x)  
**Target Model:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`, ~2.19 GiB lower VRAM than `UD-IQ3_S`, fitting `256K + GPU Vision` in `19,987.4 MiB` on RX 7900 XT 20 GB)  
**Draft Stack:** `Qwen4-35B-A3B-DFlash2-Q6_K-v3` + `Adaptive-K (2..5)` + `VocabTrim=98304 LUT` (`K=q5_0 / V=q4_0`, `-ub 512`)  
**`llama.cpp` Branch:** `rdna3-opt` (commit [`0dd6fc8a8`](patches/0001-rdna3-optimize-GSQ-RCO-IQ1_M-IQ2-IQ3-Q8_0-BF16-kernels-Waves-21-24.patch))

---

## 1. Benchmark Results (`GSQ-RCO IQ3_S` Pre-W21 → Wave 24 vs `UD-IQ3_S`)

| Configuration | Prefill (`pp`) | Decode (`core_avg`) | Mean `AL` | `step_med` | `tgt_gpu_med` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `GSQ-RCO` pre-W21 (`64K`) | `2,938.32 t/s` | `227.58 t/s` | `—` | `—` | `11.59 ms` | `—` |
| **`GSQ-RCO` Wave 24 (`64K`)** | **`3,057.72 t/s`** (`+4.1%`) | **`262.95 t/s`** (`+15.5%`) | `3.33` | `11.89 ms` | **`10.29 ms`** | **`17,270.0 MiB`** |
| `UD-IQ3_S` Wave 24 (`64K`) | `3,120.42 t/s` | `255.39 t/s` | `3.25` | `11.88 ms` | `10.32 ms` | `19,447.5 MiB` |
| `GSQ-RCO` pre-W21 (`120K`) | `2,773.63 t/s` | `225.31 t/s` | `—` | `13.30 ms` | `11.68 ms` | `—` |
| **`GSQ-RCO` Wave 24 (`120K`)** | **`2,872.80 t/s`** (`+3.6%`) | **`281.36 t/s`** (`+24.9%`, `+10.3%` vs `UD`) | `3.66` | **`11.89 ms`** | **`10.33 ms`** | **`17,878.8 MiB`** |
| `UD-IQ3_S` Wave 24 (`120K`) | `2,922.60 t/s` | `255.15 t/s` | `3.32` | `12.01 ms` | `10.37 ms` | `20,066.3 MiB` |
| **`GSQ-RCO` Wave 24 (`128K -np 2 + GPU Vision`)** | `2,871.63 t/s` | `259.64 t/s` | `3.28` | `11.95 ms` | `10.37 ms` | **`18,721.0 MiB`** |
| **`GSQ-RCO` Wave 24 (`256K + GPU Vision`)** | `2,866.84 t/s` | **`283.17 t/s`** | `3.68` | `11.92 ms` | `10.35 ms` | **`19,987.4 MiB`** |

* **Isolated `B=4` (`d=0`):** `GSQ-RCO` target GPU median dropped from `10.994 ms` to **`9.681 ms`**, beating `UD-IQ3_S` (`9.750 ms`).
* **Fusion Audit:** `4D2_hc_up_pre_q8_0 = 600/600` hits on `GSQ-RCO` (`4D2_hc_up_pre_q6_K = 600/600` on `UD-IQ3_S`), `0` graph rebuilds at `d=0`, `0 B` VGPR register spill across all modified kernels.

---

## 2. Engineering Breakdown (Waves 21–24)

1. **`P0-1` — `Q8_0` Shared Expert Pre-MLP Fusion (`fusion.cu`, `mmvq.cu`, `mmvq.cuh`):**
   Added `rdna3_hc_up_pre_kernel<GGML_TYPE_Q8_0>` + `4D2_hc_up_pre_q8_0` (replacing `Q6_K`-only `UD-IQ3_S` path for `GSQ-RCO`'s `Q8_0` shared experts; `GGML_RDNA3_HC_UP_PRE_Q8_0`, default `1`) and matched `4B1`/`4D2` MMQ cache panel emission to exact `mmq_few_wmma_ncols_range` thresholds (`11 → 1` `quantize_q8_1` calls/step).
2. **`P0-2` — MoE `down` `K=512` Half-Warp Kernel & Register Reuse (`mmvq.cu`):**
   Added `rdna3_mul_mat_vec_q_moe_hw16` for `K=512` (`IQ3_S`/`IQ3_XXS`/`IQ2_S`, `GGML_RDNA3_MOE_DOWN_HW16`, default `1`) and `u[0..7]` + `yd` register reuse (`rdna3_vec_dot_iq3_s_q8_1_u`, `rdna3_vec_dot_iq3_xxs_q8_1_u`) without LDS LUT staging.
3. **`P0-3` — GDN + `mmq-few-wmma` `Q8_0` (`fusion.cu`, `mmq-few.cu`):**
   Added `rdna3_gdn_norm_sigmoid_mmq_q8_128<is_d4>` + `Q8_0` support in `mmq-few.cu` (`GGML_RDNA3_MMQ_FEW_Q8_0`, default `0` after A/B showed `mul_mat_vec_q` faster at `B=4`).
4. **`P1-1` — Zero-LDS `BF16` Fast MMVF (`mmvf.cu`):**
   Added `rdna3_mul_mat_vec_bf16_f32` (`GGML_RDNA3_BF16_MMVF`, default `1`, 4 warps/block, zero LDS).
5. **`P1-2` — `IQ1_M` Fused MMQ, `IQ2_*` Fusion & Sign-Negation (`mmq.cu`, `mmq.cuh`, `mmq-load-tiles.cuh`, `mmq-config-rdna3.cuh`, `mmq-instance-iq1_s.cu`, `vecdotq.cuh`):**
   * Added full `GGML_TYPE_IQ1_M` MMQ + `FUSE_MMQ_GLU` support using 1-cycle `ggml_hip_perm` (`iq1s_grid_gpu` entries in `{0,1,2}` scaled by 8) — eliminating all `dequantize_block_iq1_m` + `convert_unary` + `rocBLAS` fallback overhead on `blk.1`.
   * Added `FUSE_MMQ_GLU` for `IQ2_{S,XS,XXS}` and `unpack_ksigns_u8` + `ggml_hip_iq_negate4_nibble` across `IQ2_{XXS,XS}`, `IQ3_XXS`, and `IQ3_S`.
6. **Wave 24 — LDS-Only Barriers & Paired `q8_0_16` WMMA (`mmq.cuh`, `mmq-vec-dot.cuh`):**
   * Added `ggml_cuda_mmq_syncthreads_lds()` using workgroup `"local"` acquire/release fences + `s_barrier`, eliminating `buffer_gl0_inv` (`4×` per K-tile) inside `mul_mat_q` so IQ LUT grids stay resident in the 32 KB L0 vector cache (`0` `buffer_gl0_inv` verified in `llvm-objdump`).
   * Paired `k01 += 8` with `float2` `ds_load_b64`, factored `dB`, and `#pragma unroll 1` in `ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma` (`IQ1_M`, `IQ2_XS`, `IQ2_S`), cutting `J=16` VGPRs from `239–248` down to **`107–128`** at **`0 B` spill**.

---

## 3. Parity & Rejected Experiments

* **Numerical Parity:** Verified `PARITY_OK` on `p512` prefill+decode (`GSQ-RCO IQ3_S`) and 31–33% lower mean `|Δlogprob|` vs CPU (`-ngl 0`) for Wave 21 `BF16` MMVF / `Q8_0` HC up-pre compared to stock GPU (`task-11170`).
* **Rejected Approaches (Do Not Re-enable):**
  1. `GGML_RDNA3_Q8_MMQ_PREFILL=1`: regressed prefill `+29.8 ms/chunk` vs rocBLAS F16.
  2. `GGML_RDNA3_MMQ_FEW_Q8_0=1`: slower than `mul_mat_vec_q` at `B=4` (kept default `0`).
  3. LDS-staging `iq3s_grid`/`iq3xxs_grid` in `mul_mat_q` / MoE decode: 32-way LDS bank conflicts (`+4.6 ms/chunk` prefill, `+65 µs` decode `hw16`), whereas 2 KB `iq3s_grid` fits in 32 KB L0 cache.
  4. `threads_per_row = 16` + `occupancy = 4` (`J=16`) in `mul_mat_q`: regressed `mul_mat_q` `+32 ms/chunk` on `GSQ` and `+14 ms/chunk` on `UD` (reverted in Wave 24).

---

## Artifacts
* [`patches/`](patches/) — Patch `0001` (`0dd6fc8a8` on `rdna3-opt`).
* [`data/`](data/) — Raw Wave 24 JSON benchmarks (`gsq_w24_*`, `ud_w24_*`, `parity_0k_*`).
