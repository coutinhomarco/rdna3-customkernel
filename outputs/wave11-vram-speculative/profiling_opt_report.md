# Qwen4-35B-A3B Complete HIP Kernel Profiling & Optimization Analysis (RX 7900 XT)

**Build:** `/home/marco/Projects/llama.cpp-rocm` — branch `wave11-qwen4-vram` (`e7c36fa`)  
**Model:** `Qwen4-35B-A3B-UD-IQ3_S` (`27.75 GiB`, `q5_0`/`q4_0` KV, FlashAttention ON)  
**Hardware:** AMD Radeon RX 7900 XT (`gfx1100`, 20,464 MiB VRAM, 282 W cap, `power_dpm_force_performance_level = auto`)

---

## 1. Key Discovery: Why `pp512` Looked Slow (`1,928 t/s`) vs True Steady-State (`3,267 t/s`)

Uninstrumented 5-rep `llama-bench` (`-p 512`) showed **`2,356.94 ± 553.58 t/s`** — jumping randomly between `~1,928 t/s` and `~3,048 t/s` because `power_dpm_force_performance_level = auto` (idle `SCLK: 115 MHz`, `MCLK: 96 MHz`) + CPU `powersave` governor fails to ramp clocks consistently within a ~200 ms burst.

When the GPU is kept at steady-state clocks (`-p 2048 -n 64 -r 5`), variance collapses to **`0.6%`**:
- **`pp2048 @ d=0`:** **`3,266.70 ± 21.55 t/s`**
- **`tg64 @ d=0`:** **`86.32 ± 0.85 t/s`** (`118.19 t/s` with 64K MTP)

---

## 2. Full HIP Kernel Breakdown (Instrumented via `libhip_trace.so`, Graphs OFF)

### 2.1 Prefill (`pp512 @ d=0`, `527.37 ms` across 2 passes = `6,674` launches)

| Kernel Family | Time (2 passes) | Share | Launches | Top Kernels / Notes |
|---|---:|---:|---:|---|
| **Quantized MMQ (`mul_mat_q`)** | `224.19 ms` | **42.5%** | 572 | `Q8_0` (`11.1%`), `Q5_K` (`10.3%`), `IQ3_S` (`7.6%`, `MMQ_X=16`), `IQ3_XXS` (`5.3%`), `IQ2_S` (`5.3%`), `Q4_K` (`3.0%`) |
| **Elementwise / Copies / Fill** | `72.18 ms` | **13.7%** | 2,086 | Includes 1 cold `op_repeat` (`19.13 ms`; steady-state `op_repeat` is `0.043 ms`) |
| **Other (`mm_ids_helper`, `dequant`, `mmvf`)** | `71.84 ms` | **13.6%** | 1,574 | `mul_mat_vec_f<1,256>` (`5.0%`), `mm_ids_helper<8>` (`2.2%`), `dequantize_block_q6_K<half>` (`2.0%`) |
| **HC / Activations** | `44.44 ms` | **8.4%** | 864 | `dsv4_hc_post_f32` (`3.3%`), `op_silu` (`2.3%`) |
| **rocBLAS GEMM (`Cijk`)** | `41.63 ms` | **7.9%** | 596 | `Q6_K` (`output.weight`) + F16/F32 dense GEMMs |
| **GDN / SSM / Conv** | `23.69 ms` | **4.5%** | 180 | `gated_delta_net_cuda` (`3.5%`) |
| **QSA Indexer / TopK / Rows** | `19.36 ms` | **3.7%** | 308 | Grows to `145.70 ms` (`2.2%`) at `d=16384` |
| **RMSNorm / Norm** | `16.27 ms` | **3.1%** | 428 | — |
| **RoPE / FlashAttention / Q8_1** | `13.74 ms` | **2.6%** | 66 | FA is `1.0%` at `d=0`, rising to **`8.8%` (`574.85 ms`, `2.01 ms/call`)** at `d=16384` |

### 2.2 Pure Decode (`tg64 @ d=0`, `1,432.20 ms` across 65 tokens = `125,629` launches, `1,932`/tok)

| Kernel Family | Time (65 tok) | Share | Launches | Top Kernels / Notes |
|---|---:|---:|---:|---|
| **MatVec (`MMVQ` + `MMVF` + Elementwise/Copies)** | `761.74 ms` | **53.2%** | 59,207 | `IQ4_NL` (`11.7%`), `Q5_K` (`6.8%`), `Q8_0` (`6.3%`), `mul_mat_vec_f` (`5.2%`), `op_add` (`3.7%`), `scale_f32` (`3.1%`) |
| **HC / Activations** | `191.48 ms` | **13.4%** | 23,010 | `rdna3_silu_q8_256` (`3.5%`), `dsv4_hc_pre_f32` (`3.2%`), `dsv4_hc_post_f32` (`2.9%`) |
| **RMSNorm / Norm** | `127.24 ms` | **8.9%** | 13,910 | `rdna3_hc_rms_norm_mul_q8_2048` (`3.5%`), `rms_norm_f32` (`2.2%`) |
| **Other (`topk_moe`, `mm_ids`, etc.)** | `101.55 ms` | **7.1%** | 8,320 | `topk_moe_cuda<256>` (`2.4%`) |
| **QSA Indexer / TopK / Rows** | `79.94 ms` | **5.6%** | 6,167 | — |
| **Quantize Q8_1** | `61.56 ms` | **4.3%** | 7,865 | Remaining un-fused `quantize_q8_1` |
| **GDN / SSM / Conv** | `60.49 ms` | **4.2%** | 5,850 | — |
| **FlashAttention (`fattn-vec`)** | `33.48 ms` | **2.3%** | 650 | `51.5 us/call` |
| **RoPE** | `14.72 ms` | **1.0%** | 650 | — |

*(Note: Under normal execution with HIP Graphs ON, per-launch host overhead vanishes and `tg64 @ d=0` runs at `86.3–86.8 t/s` = `11.5 ms/tok`.)*

---

## 3. Phase B Kernel Dispatch Tuning Results (`pp2048` + `tg64`, 5-rep)

| Variant | `pp2048 @ d=0` | `tg64 @ d=0` | Finding / Decision |
|---|---:|---:|---|
| **Baseline (`e7c36fa`)** | **`3,266.70 ± 21.55`** | **`86.32 ± 0.85`** | Optimal default |
| `GGML_RDNA3_MMVF_MAX_BS=128` | `3,269.55 ± 23.43` | `86.49 ± 0.82` | Neutral (within noise) |
| `GGML_RDNA3_MMVF_MAX_BS=64` | `3,265.86 ± 23.26` | `84.95 ± 0.83` | Slight decode regression (`-1.4 t/s`) — **Reverted** |
| `GGML_RDNA3_TRANSP_MMVF=0` (`rocBLAS`) | `3,265.65 ± 27.95` | `87.07 ± 0.81` | Neutral on prefill (`-1 t/s`) — **Reverted** |
| `GGML_RDNA3_Q6K_MMQ=1` (`Q6_K -> MMQ`) | `3,184.46 ± 21.84` | `86.89 ± 0.77` | Regressed prefill **`-82.2 t/s`** (`rocBLAS` faster for `Q6_K` at `ne11 >= 512`) — **Reverted** |

---

## 4. Practical Takeaways

1. **Prefill is already at `3,267 t/s` steady-state** (`200 ms` `pp512` bursts only looked like `1,928 t/s` when `power_dpm_force_performance_level = auto` hadn't ramped clocks). For benchmarking or long-prompt sessions, `high` DPM (`echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level`) eliminates the `1,928 -> 3,267 t/s` ramp penalty.
2. **Existing RDNA3 kernel dispatch (`e7c36fa`) is well-tuned:** `rocBLAS` beats `MMQ` for `Q6_K` at `ne11 >= 512`, and `MMQ` `J_best=16` is optimal for 256-expert MoE (`ncols_opt=16`).
3. **Why RTX 5070 (12 GB) vs RX 7900 XT (20 GB) differs:** RTX 5070 has higher peak FP16/INT8 Tensor Core FLOPS for dense prefill on models that fit in 12 GB, whereas RX 7900 XT fits the entire `27.75 GiB` `Qwen4-35B-A3B` (`17.1 GiB` GPU + `11.3 GiB` host PLE) at `3,267 t/s` prefill and `118 t/s` 64K MTP decode.


---

## MMQ (`mul_mat_q`) Optimization Campaign (`gfx1100`)

Committed in `/home/marco/Projects/llama.cpp-rocm` (`wave11-qwen4-vram` @ `5691209`).

### 1. Kernel Resource Audit (`libggml-hip.so` AMDHSA Metadata)
All 6 hot `mul_mat_q` instantiations had `scratch = 0` (zero VGPR spills):
- `Q8_0` (`J=128, fallback=true`): `vgpr=246, sgpr=44, max_wg=256`
- `Q5_K` (`J=128, fallback=false`): `vgpr=241, sgpr=37, max_wg=128`
- `IQ3_S` (`J=16, fallback=false`): `vgpr=167, sgpr=42, max_wg=128`
- `IQ3_XXS` (`J=16, fallback=false`): `vgpr=189, sgpr=42, max_wg=128`
- `IQ2_S` (`J=16, fallback=false`): `vgpr=163, sgpr=42, max_wg=128`
- `Q4_K` (`J=16, fallback=false`): `vgpr=88, sgpr=42, max_wg=128`

### 2. Experiments & Results (`Qwen4-35B-A3B-UD-IQ3_S`, `-ngl 99 -fa 1 -ctk q5_0 -ctv q4_0 -d 0`)
- **Winner — `Q8_0` -> `dequant + rocBLAS` on `RDNA3.0` (`gfx1100`) when `ne11 > 64`** (`ggml/src/ggml-cuda/mmq.cu`):
  - `ub=512` (`pp2048`): `3,267.37 ± 26.13` -> **`3,562.46 ± 26.68 t/s`** (`+295.1 t/s`, **`+9.0%`**; `tg64` unchanged at `86.50–86.79 t/s`)
  - `ub=256` (`pp2048`): `2,555.13 ± 14.64` -> **`3,007.04 ± 29.12 t/s`** (`+451.9 t/s`, **`+17.7%`**; `tg64` `86.74 t/s`)
  - `ub=128` (`pp2048`): `1,656.17 ± 8.75` -> **`2,061.87 ± 15.78 t/s`** (`+405.7 t/s`, **`+24.5%`**)
  - `ub=64` (`pp2048`): MMQ `1,352.34 ± 2.05` vs rocBLAS `1,344.96 ± 3.13 t/s` -> kept MMQ for `ne11 <= 64`.
- **Rejected:**
  - `Q5_K` -> `rocBLAS` (`ne11 > 128`): `3,237.10 ± 24.88 t/s` (`-30.3 t/s`, reverted).
  - `mmq-config-rdna3.cuh` `Q5_K` `(256, 1, 128, 128)`: `2,798.31 t/s` (reverted).
  - `mmq-config-rdna3.cuh` MoE `J=16` `I=128, nthreads=256` (`IQ3_S`, `IQ3_XXS`, `IQ2_S`) + `Q4_K` `occupancy=2`: `2,825.19 t/s` (reverted).

### 3. Re-Profiling Verification (`pp512 @ d=0`, `libhip_trace.so`)
- `mul_mat_q<(ggml_type)8, ...>` (`Q8_0`, previously #1 kernel at `58.50 ms` / `11.1%` / `218` calls) is completely eliminated from prefill.
- `MMQ/MatVec Other` dropped from `572` calls (`42.5%`) to `354` calls (`35.2%`), while `rocBLAS/GEMM` absorbed the `218` calls (`596 -> 814` calls, `41.63 -> 56.80 ms`).
- Greedy `--temp 0 --seed 42` generation verified clean and coherent.
