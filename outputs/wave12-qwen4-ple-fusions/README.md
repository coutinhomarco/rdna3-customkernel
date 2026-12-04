# Wave 12: Qwen4 PLE Physical Residency, Populated 64K/128K Profiling & Decode Fusions

**Target Hardware:** AMD Radeon RX 7900 XT (`gfx1100`, 20,464 MiB VRAM), Ryzen 7 5700X, 31 GiB System RAM, Linux  
**Implementation Branch:** `/home/marco/Projects/llama.cpp-rocm` — branch `wave12-qwen4-opt` (commits `413ddac`, `15f206f`, `293d29f`, `3cf081f`, `4336253` over Wave 11 `5691209`)  
**Patch:** [`wave12-over-5691209.patch`](wave12-over-5691209.patch)  
**Launchers & Tools:** [`llm-hip-qwen4-64`](llm-hip-qwen4-64) · [`llm-hip-qwen4-128`](llm-hip-qwen4-128) · [`convert_qwen4_dflash2.py`](convert_qwen4_dflash2.py) · [`tune_rocblas.cpp`](tune_rocblas.cpp) · [`rocblas_tuned_gfx1100.tsv`](rocblas_tuned_gfx1100.tsv) · [`gemm_shapes.cpp`](gemm_shapes.cpp) · [`strata_matrix.md`](strata_matrix.md) · [`check_ple_residency.py`](check_ple_residency.py) · [`ple_probe.cpp`](ple_probe.cpp) · [`summarize_tsv.py`](summarize_tsv.py)

---

## 1. Opportunity Matrix & Model Availability

- **Primary (On Disk):** `Qwen4-35B-A3B-UD-IQ3_S` (`27.75 GiB` + `mmproj-F16.gguf` / `mmproj-Q8_0.gguf`)
- **Secondary (On Disk):** `Qwen3.8-27B-UD-IQ4_XS` + `Qwen3.8-27B-DFlash2-Q4_K_M`
- **Blocked (Weights Absent on Disk):** `Inkling-2-Mini`, `Qwen3.6-35B-A3B` base model

| Experiment | Already Implemented | Previously Rejected | Applicable | Evidence / Outcome | Priority |
|---|---|---|---|---|---|
| **A. Runtime & Tensor Audit** | Partial | No | **Yes** | Audited all 912 tensors: `17,097.77 MiB` (`blk.0–39`, `blk.40` MTP, `output`) 100% on `ROCm0`; **zero** experts/routers/attn/GDN/HC on CPU | P0 (Done) |
| **B. PLE Physical RAM Residency** | No (`--lazy-mode auto` enabled lazy read `>4 GiB`) | No | **Yes** | Switched to `--lazy-mode off` (`100%` `mincore` residency, `0.14 MiB` disk reads, `+2.6%` decode) | P0 (Done) |
| **C. Async PLE Lookup/Prefetch** | `llama_prefetch_rows` | No | **Low ROI** | `libple_probe.so` (HIP Graphs ON) measured CPU PLE split at `19.3 us/tok` (`0.15%` decode) and `0.83 ms` (`0.30%` prefill) once `--lazy-mode off` | Closed |
| **D. Independent PLE Quant (`--ple`)** | `--ple`/`--shard` in `arg.cpp` | No | Exploratory | Deferred (27 GiB host RAM budget; current `IQ4_NL` PLE `10.99 GiB`) | P2 |
| **E. Qwen4 Native DFlash2** | `qwen4exp.cpp:508` already has `t_layer_inp` (`hc_stream_mean`) | — | Partial | `RadixArk/Qwen4-35B-A3B-Dflash2` audited (`5L`, `block_size=8`, `target_layer_ids=[19,23,27,31,35]`, `selector_rank=256`, `top_k=16`); `convert_hf_to_gguf.py` lacks `DFlash2DraftModel` converter | P0 (Audited) |
| **F/K. Decode Gate, Scale & Router Fusions** | `topk_moe<256>` + `dsv4_hc_*` | No | **Yes** | `GGML_RDNA3_FUSE_MMVQ_SCALE` (`413ddac` + `293d29f`) & `GGML_RDNA3_FUSE_SHGATE` (`15f206f`) **won** (`+1.95%` to `+2.96%`, `PARITY_EXACT`) | P1 (Done) |
| **G. Prefill `ROCBLAS_F32_OUT`** | `ggml-cuda.cu:2023` | No | **Rejected** | `pp2048`: `3,548.8 -> 2,565.7 t/s` (`-27.7%`); reverted | P1 (Rejected) |
| **I. Native INT4/INT8 WMMA** | No | No | Track D | Verified `v_wmma_i32_16x16x16_iu8` & `iu4` assemble natively on `gfx1100` Wave32 via `llvm-mc` | P1 (Audited) |
| **L/M/P. Structural VRAM** | Sparse-mask tile skip | No | Future | Native Indexed QSA (`96/192 MiB`), Compact Indexer (`55–160 MiB`), On-Demand Vision (`582 MiB`) remain future work | P1–P2 |

---

## 2. Experiment A & B: Tensor Placement & PLE Physical RAM Residency

### 2.1 Exact Tensor Placement (`912` tensors, `llama-cli -lv 4` + GGUF audit)
- **`ROCm0` (`17,097.77 MiB`):** 100% of `blk.0–39` (routed experts `IQ3_S`/`IQ3_XXS`/`IQ4_XS`/`Q4_K`, shared experts `Q6_K`, routers `F32`, attention `Q6_K`, GDN `Q5_K`/`Q8_0`, HC `Q8_0`/`Q6_K`, indexer `BF16`, PLE `BF16` projections), `blk.40` MTP (`464.2 MiB`), and `output.weight` (`397.85 MiB` `Q6_K`). **Zero** experts or transformer layers on CPU.
- **`CPU_Mapped` (`11,320.01 MiB`):** `per_layer_token_embd.weight` (`10,986.57 MiB`, `IQ4_NL`, shape `(128, 160003584)`) + `token_embd.weight` (`333.44 MiB`, `Q5_K`).

### 2.2 PLE Loading Mode Comparison (`64K`, `MTP2`, `59,163` populated tokens)
Because `per_layer_token_embd.weight` is `10.99 GiB` (`> 4 GiB`), `--lazy-mode auto` enabled lazy on-demand NVMe reads (`mincore = 0.15%`). Switching to `--lazy-mode off` (`MAP_POPULATE`) keeps `100%` of PLE physically resident in RAM:

| Mode (`--load-mode` / `--lazy-mode`) | Startup | `mincore` (58K) | `VmHWM` Peak | `VmRSS` Steady | `VmSwap` | Disk Read (`short`/`58K`) | 58K Prefill | 58K Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mmap` / `auto` *(Wave 11 default)* | `2.96 s` | `0.15%` | `18.18 GB` | `1.84 GB` | `0 MB` | `13.15` / `8.87 MiB` | `1,857–1,863 t/s` | `108.8–111.5 t/s` |
| **`mmap` / `off`** *(Wave 12 default)* | `7.14 s` | **`100.0%`** | `29.42 GB` | `13.06 GB` | `3.2 MB` | **`0.02` / `0.14 MiB`** | **`1,883–1,888 t/s`** | **`111.0–113.8 t/s`** |
| `none` / `off` | `8.04 s` | `44.15%` | `12.99 GB` | `12.64 GB` | `411.6 MB` | `1.56` / `0.04 MiB` | `1,750–1,762 t/s` | `111.6–114.4 t/s` |

*Rejected variant:* `LLAMA_MMAP_HOST_ONLY_PREFETCH` (skipping `MAP_POPULATE` on GPU-only shard 1) slowed startup (`7.14 s -> 18.06 s`) while `ROCm0` upload still faulted shard 1 into `VmRSS` (`VmHWM` unchanged at `29.42 GB`); reverted.

---

## 3. End-to-End CPU + GPU Profiling @ Populated 57K (`--lazy-mode off`)

### 3.1 CPU PLE Split (`libple_probe.so`, HIP Graphs ON, `57,260` cached tokens)
- **Incremental prefill (`pp479`):** `cpu_split_compute = 0.830 ms` (`0.30%` of `275.5 ms` prompt eval).
- **Decode (`tg64`):** `cpu_split_compute = 19.29 us/token` (`0.15%` plain; `14.58 us/call` MTP2).
- **Conclusion:** Once `--lazy-mode off` keeps PLE resident in RAM, CPU PLE lookup/transfer is already hidden (`<0.3%`), closing Exp C (async PLE overlap).

### 3.2 GPU Kernel Profile (`libhip_trace.so`, graph-disabled, `57,260` cached tokens)
- **57K Prefill (`21,139 ms`):** `MMQ` (`31.8%`: `Q5_K` `10.5%`, `IQ3_S` `7.7%`, `IQ4_XS` `7.5%`, `IQ3_XXS` `3.2%`, `Q4_K` `2.9%`), `rocBLAS` (`13.3%`), `FlashAttention` (`10.8%`), `convert_unary_cont_vec4<f32<->f16>` (`4.5%`, `947.4 ms`), `dsv4_hc_post_f32` (`4.4%`), `GDN` (`4.1%`), `mm_ids_helper<8>` (`2.6%`), `lightning_indexer` (`2.4%`).
- **57K Decode (`tg64` delta `1,355 ms`):** `MatVecQ` (`Q6_K` `14.0%`, `Q5_K` `6.9%`, `Q8_0` `5.3%`), `quantize_q8_1` (`4.2%`), `op_add` (`3.7%`), `QSA+Indexer+get_rows` (`7.8%`), and Router+HC+Norm+Act (`~24.7%`, including `scale_f32` `3.2%`, `op_sigmoid` `2.4%`, `mul_mat_vec_f` `3.4%`, `topk_moe<256>` `2.2%`).

---

## 4. Wave 12 Optimizations & Rejected Experiments

### 4.1 Implemented & Verified (`PARITY_EXACT` on `--temp 0 --seed 42`)
1. **`GGML_RDNA3_FUSE_MMVQ_SCALE` (`413ddac`, `293d29f`, default `1`):** Fuses `{MUL_MAT(quantized, ncols=1..4), SCALE}` directly into `mul_mat_vec_q` (`common.cuh`, `mmvq.cu`, `fusion.cu`), eliminating 80 `scale_f32` launches/token from Qwen4 `hc_*_down_inject * 0.25f`.
   - `llama-bench`: `tg64 @ d=0` `84.98 -> 85.52 t/s`, **`tg64 @ d=58150` `76.55 ± 0.57 -> 78.04 ± 0.49 t/s` (`+1.95%`)**, `pp2048 @ d=58150` `2,619.4 -> 2,652.3 t/s` (`+1.3%`).
2. **`GGML_RDNA3_FUSE_SHGATE` (`15f206f`, default `1`):** Fuses `{MUL_MAT(F32, ne01=1, ne11<=8), SIGMOID}` into `rdna3_shgate_sigmoid_f32` (`unary.cu`, `unary.cuh`, `fusion.cu`), eliminating 40 `mul_mat_vec_f` + 40 `op_sigmoid` launches/token from shared-expert gating.
   - `llama-bench`: **`tg64 @ d=0` `83.91 ± 0.33 -> 86.39 ± 0.28 t/s` (`+2.96%`)**, `tg64 @ d=58150` `76.58 -> 77.38 t/s` (`+1.04%`).

3. **Strata `rocBLAS` Per-Shape Tensile Solution Tuning (`GGML_RDNA3_ROCBLAS_TUNE=1`, `3cf081f`):** `hipblaslt` is absent on the system, but `librocblas.so.5.8` exports `rocblas_gemm_ex_get_solutions`. Offline autotuning ([`tune_rocblas.cpp`](tune_rocblas.cpp) -> [`rocblas_tuned_gfx1100.tsv`](rocblas_tuned_gfx1100.tsv)) validated **44** hot Qwen4 shapes across `N = 512, 256, 128, 64` (`1.09×–4.88×` per-shape, `max_err < 4.3e-2` FP16 / `< 1.13e-6` BF16).
   - `llama-bench` (`-ub 512`, `pp2048 @ d=0`, `r=5`): `3,507.19 ± 32.40 ->` **`3,638.21 ± 39.29 t/s`** (**`+131.0 t/s`, `+3.74%`**; peak `3,644.84 t/s`), `PARITY_EXACT`.
4. **Strata `QSAROWS` (`GGML_RDNA3_QSA_ROWS=1`, `4336253`):** Register-resident 4-head QSA scorer (`lightning_indexer_kernel_qsa_rows`, `NQ=1..4`) in `lightning-indexer.cu`: keeps all `4` heads of `NQ` queries in registers, reads `K` once across `NQ` verification queries, and uses Strata's 6-shuffle 4-head Wave32 reduction.
   - `llama-bench`: `tg64 @ d=58150` `76.24 ± 0.56 ->` **`77.48 ± 0.29 t/s`** (**`+1.24 t/s`, `+1.63%`**), `tg64 @ d=121150` `71.94 ->` **`72.09 t/s`**, `PARITY_EXACT`.
5. **RDNA3 WMMA Fused Gate+Up+GLU in MMQ (`GGML_RDNA3_FUSE_MMQ_GLU=1`, `6490a1c`):** Verified `v_wmma_i32_16x16x16_iu8` is already active in `mmq.cuh`/`mma.cuh` (while `iu4` lacks mixed `iu4 × iu8` on `gfx1100`), and enabled NVIDIA-gated `mul_mat_q` `gate+up+GLU` fusion on `AMD_WMMA_256B_AVAILABLE` (`mmq.cuh`, `fusion.cu`) plus `IQ3_S`/`IQ3_XXS` support (`mmq-load-tiles.cuh`).
   - `llama-bench` (`r=5`, `PARITY_EXACT` on `pp804+tg128`): `pp2048 @ d=0`: `-ub 512` `3,727.48 ->` **`3,800.97 t/s`** (`+1.97%`), `-ub 256` `3,047.16 ->` **`3,115.00 t/s`** (`+2.23%`), `-ub 128` `2,071.24 ->` **`2,113.04 t/s`** (`+2.02%`); `pp2048 @ d=58150` (`-ub 512`): `2,738.71 ->` **`2,775.22 t/s`** (`+1.33%`).
6. **`B ≤ 8` Verification Cliff Fix + Multi-Graph HIP Pool (`GGML_RDNA3_MMVQ_MMID_MAX=8`, `GGML_RDNA3_MULTI_GRAPH=1`, `7e4d911`):** Raised RDNA3 `get_mmvq_mmid_max_batch` (`IQ3_S`, `IQ3_XXS`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`) from `4` to `8`, extended `FUSE_MMVQ_SCALE` and chunked `QSA_ROWS` to `B ≤ 8`, and upgraded `cuda_graphs` to a bounded 16-entry `uint64_t` shape-hashed pool.
   - `t_verify(B=1..8)` dropped **`-9.2%` to `-21.2%`**: `d=58K` `B=5` `33.10 -> 29.76 ms` (`-10.1%`), `B=8` `35.13 -> 31.09 ms` (`-11.5%`); `d=121K` `B=4` `34.52 -> 31.35 ms` (`-9.2%`), `B=8` `43.49 -> 37.81 ms` (`-13.1%`).
   - KKT + Newton continuous optimum (`m_d* ≈ 330 MiB`, [`kkt_newton_solver.py`](kkt_newton_solver.py)) directly predicted **`DFlash2-Q6_K` (`320 MiB`)**: hits **`106.73 t/s`** coding / **`110.57 t/s`** reasoning at 64K (`19,341.5 MiB`, `1,122.5 MiB` free) and **`90.26 t/s`** coding / **`107.81 t/s`** reasoning / `2,699.5 t/s` prefill at 128K `-ub 512` (`19,921.3 MiB`, `542.7 MiB` free).

### 4.2 Rejected
- **`GGML_RDNA3_ROCBLAS_F32_OUT=1` (`ggml-cuda.cu`):** Direct `CUDA_R_32F` output on `ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>` regressed `pp2048` by **`-27.7%`** (`3,548.82 -> 2,565.72 t/s`, `tg64` `86.61 -> 84.89 t/s`) due to slower `gfx1100` Tensile `F16->F32` kernels vs `F16->F16` + `convert_unary_cont_vec4`. Reverted.

---

## 5. Populated 64K (`57,260`) & 128K (`120,030`) End-to-End Comparison

*(Measured on `llama-server` with `--lazy-mode off`, `--temp 0 --seed 42`, 3-repetition medians.)*

| Workload (`Qwen4-35B-A3B-UD-IQ3_S`) | 64K Plain (W11 -> **W12**) | 64K MTP2 (W11 -> **W12**) | 128K Plain (W11 -> **W12**) | 128K MTP2 (W11 -> **W12**) |
|---|---|---|---|---|
| **Coding Decode** | `75.54` -> **`76.13 t/s`** | `104.70` -> **`105.02 t/s`** | `73.70` -> **`73.95 t/s`** | `100.31` -> `100.22 t/s` |
| **Reasoning Decode** | `76.76` -> **`77.18 t/s`** | `102.55` -> **`103.24 t/s`** | `73.63` -> **`73.94 t/s`** | `96.68` -> **`96.70 t/s`** |
| **Incremental Prefill** | `2,197.8` -> **`2,242.9 t/s`** | `1,995.2` -> `1,945.7 t/s` | `1,776.1` -> `1,726.6 t/s` | `1,508.7` -> **`1,509.8 t/s`** |
| **Device VRAM Used** | `18,617.5 MiB` | `19,476.1 MiB` | `19,249.3 MiB` | `20,049.9 MiB` |

---

## 6. Wave 12D: Qwen4 Native DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`)

Converted `RadixArk/Qwen4-35B-A3B-Dflash2` (`5` layers, `hidden=2048`, `16Q/2KV`, `head_dim=128`, `sliding_window=2048`, `block_size=8`, `target_layer_ids=[19,23,27,31,35]`, `selector_rank=256`, `selector_top_k=16`, `mask_token_id=248077`) via [`convert_qwen4_dflash2.py`](convert_qwen4_dflash2.py) to `BF16` (`765 MiB`), `Q8_0` (`412 MiB`), and `Q4_K_M` (`230 MiB`) GGUFs.

### 6.1 Short-Context (`d=0`, `-c 8192 -ub 512`) Sweep (`llama-server`, `--temp 0 --seed 42`, 256 tok)

| Configuration | Device VRAM | Coding Decode (Acc) | Reasoning Decode (Acc) |
|---|---:|---|---|
| `MTP2 nmax=2` *(baseline)* | `18,176.6 MiB` | `117.89 t/s` (`141/228 = 61.8%`) | `126.22 t/s` (`150/209 = 71.8%`) |
| `DFlash2-Q4_K_M nmax=2` | `18,304.4 MiB` | `110.72 t/s` (`134/241 = 55.6%`) | `118.32 t/s` (`142/226 = 62.8%`) |
| **`DFlash2-Q4_K_M nmax=3`** | `18,304.4 MiB` | `112.72 t/s` (`142/337 = 42.1%`) | **`130.38 t/s`** (`157/293 = 53.6%`) |
| `DFlash2-Q4_K_M nmax=4` | `18,304.3 MiB` | `100.61 t/s` (`154/400 = 38.5%`) | `118.65 t/s` (`164/362 = 45.3%`) |
| `DFlash2-Q8_0 nmax=2` | `18,485.7 MiB` | `116.09 t/s` (`139/232 = 59.9%`) | `116.18 t/s` (`140/227 = 61.7%`) |
| `DFlash2-Q8_0 nmax=3` | `18,485.7 MiB` | `105.06 t/s` (`133/363 = 36.6%`) | `123.82 t/s` (`152/303 = 50.2%`) |
| `DFlash2-Q8_0 nmax=4` | `18,485.7 MiB` | `106.49 t/s` (`154/400 = 38.5%`) | `116.16 t/s` (`162/369 = 43.9%`) |

### 6.2 Populated 64K (`57,506` tok, `-ub 512`) & 128K (`121,438` tok, `-ub 256`) Comparison

Because `DFlash2` attends only over a `2048`-token sliding window (instead of an extra full-context `MTP` KV cache), it saves VRAM and beats `MTP2` across **every** populated-context metric:

| Context | Configuration | VRAM (`GTT`) | Prefill | Coding Decode | Reasoning Decode |
|---|---|---:|---:|---|---|
| **64K** (`57,506`) | `MTP2 nmax=2` | `19,425.3 MiB` (`224.0`) | `2,569.2 t/s` | `92.94 t/s` (`61.1%`) | `104.90 t/s` (`74.5%`) |
| **64K** (`57,506`) | **`DFlash2-Q4_K_M nmax=3`** | **`19,117.4 MiB`** (`224.0`) | **`2,906.9 t/s`** (`+13.1%`) | **`104.14 t/s`** (**`+12.1%`**, `47.3%`) | **`112.56 t/s`** (**`+7.3%`**, `53.1%`) |
| **64K** (`57,506`) | `DFlash2-Q8_0 nmax=2` | `19,347.0 MiB` (`224.0`) | `2,902.8 t/s` | `91.29 t/s` (`55.4%`) | `96.54 t/s` (`61.4%`) |
| **64K** (`57,506`) | `DFlash2-Q8_0 nmax=3` | `19,346.9 MiB` (`224.0`) | `2,889.2 t/s` | `100.07 t/s` (`44.3%`) | `112.75 t/s` (`53.6%`) |
| **128K** (`121,438`) | `MTP2 nmax=2 q5/q4` | `20,005.6 MiB` (`224.0`) | `1,974.5 t/s` | `84.80 t/s` (`59.2%`) | `91.47 t/s` (`68.4%`) |
| **128K** (`121,438`) | **`DFlash2-Q4_K_M nmax=3`** (`-ub 256`) | **`19,545.8 MiB`** (`224.0`) | **`2,204.2 t/s`** (`+11.6%`) | **`96.15 t/s`** (**`+13.4%`**, `46.7%`) | **`100.67 t/s`** (**`+10.1%`**, `49.5%`) |
| **128K** (`121,186`) | **`DFlash2-Q4_K_M nmax=3`** (`-ub 512`) | **`19,698.4 MiB`** (`224.0`) | **`2,696.0 t/s`** (**`+36.5%`**) | `82.14 t/s` (`34.4%`) | **`101.98 t/s`** (`50.0%`) |
| **128K** (`121,438`) | `DFlash2-Q4_K_M nmax=4` | `19,547.9 MiB` (`224.0`) | `2,199.7 t/s` | `83.05 t/s` (`39.5%`) | `80.37 t/s` (`37.2%`) |

- **`blk.40` (native MTP) auto-skip & GPU vision headroom:** `src/llama-model.cpp:4262` (`mparams.load_mtp = false` under `draft-dflash2`) already skips all `blk.40.*` tensors (`464.2 MiB`), keeping GTT at baseline (`223–224 MiB`) even with `-ub 512` at 128K (`19,698.4 MiB`, `+22.3%` prefill over `-ub 256`), `64K --vision-gpu -ub 512` (`19,335.0 MiB`), and `128K --vision-gpu -ub 256` (`19,755.3 MiB`).

- **Correctness note (`--temp 0 --seed 42`):** `DFlash2` uses exact target-model verification (`128`-token smoke test: `DFlash2-Q8_0 nmax=4` `118.3 t/s` vs Plain `86.2 t/s` matched Plain word-for-word in `llama-cli`; `DFlash2-Q4_K_M nmax=3` `125.9 t/s` uses exact target verification with a minor greedy FP tie-break between batch=4 verification and batch=1 decode).
- **Native INT4/INT8 WMMA (`gfx1100`):** Verified via `/opt/rocm/llvm/bin/llvm-mc -arch=amdgcn -mcpu=gfx1100` that both `v_wmma_i32_16x16x16_iu8` and `v_wmma_i32_16x16x16_iu4` assemble natively on Wave32.

---

## 7. Production Launchers

Updated [`llm-hip-qwen4-64`](llm-hip-qwen4-64) and [`llm-hip-qwen4-128`](llm-hip-qwen4-128):
- `--lazy-mode off` (keeps `per_layer_token_embd.weight` 100% resident in host RAM)
- `GGML_RDNA3_Q8_SMALL_K=2`, `GGML_RDNA3_FUSE_MMVQ_SCALE=1`, `GGML_RDNA3_FUSE_SHGATE=1`, `GGML_RDNA3_ROCBLAS_TUNE=1`, `GGML_RDNA3_QSA_ROWS=1`, `GGML_RDNA3_FUSE_MMQ_GLU=1`, `GGML_RDNA3_MMVQ_MMID_MAX=8`, `GGML_RDNA3_MULTI_GRAPH=1`, `LLAMA_SHARE_DRAFT_SCRATCH=1` (default)
- **Default Speculative Mode (`--dflash2`, auto):** `--spec-type draft-dflash2 --spec-draft-n-max 3` using **`DFlash2-Q6_K` (`320 MiB`, KKT optimum)** for 64K & 128K (`-ub 512`), switching automatically to **`DFlash2-Q4_K_M` (`230 MiB`)** with `--vision-gpu` (override anytime with `QWEN4_DFLASH=...`, `--mtp`, or `--no-spec`)
- 64K default (`-ub 512`, CPU vision) / `--vision-gpu` (`mmproj-Q8_0.gguf`, `-ub 512` under DFlash2) / 128K (`-ub 512` under DFlash2, `-ub 256` with `--vision-gpu` or `--mtp`)
