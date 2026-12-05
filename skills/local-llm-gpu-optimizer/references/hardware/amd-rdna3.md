# Hardware Sheet: AMD RDNA3 (`gfx1100` / RX 7000 Series, HIP/ROCm)

> **Scope:** Empirical constants verified on AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, 336 SIMDs, 20,464 MiB GDDR6, 80 MiB Infinity Cache). Re-verify exact ceilings on other RDNA3 SKUs (7900 XTX / GRE, 7800 XT, `gfx1151` APUs) — never treat these numbers as universal across GPUs.

## 1. Architectural Ceilings & Occupancy Cliffs
- **Wavefront:** `Wave32` (default on `gfx1100`); `1,536` VGPRs per SIMD lane group.
- **VGPR Occupancy Cliffs:** `<= 96 VGPRs` → `16 waves/SIMD` | `<= 128` → `12` | `<= 192` → `8` | `<= 256` → `6`.
  - Check every custom kernel via `hipcc --save-temps` or `.vgpr_count` / `.private_segment_fixed_size` (`0` spills required!).
- **Memory Hierarchy:** Measured shader read roof **`756.9 GB/s`** (vs `800 GB/s` nominal at stock `1249 MHz` MCLK; `785.6 GB/s` at `1300 MHz`). Round-trip latency `~250 ns` → Little's Law requires **`~185 KiB` in flight** (`~47 B/wave` at `12 waves/SIMD`).
- **WMMA (`AMD_WMMA_256B_AVAILABLE`):** Native `16×16×16` FP16/BF16/INT8 (`v_wmma_i32_16x16x16_iu8`). **No mixed `iu4 × iu8` WMMA** on `gfx1100`.
- **Dual-Issue (VOPD):** Safe on Clang 24 (`0/1,253` same-parity hazards verified); re-audit after major LLVM upgrades.

## 2. Verified Kernel & Runtime Heuristics (`gfx1100`)
- **Prefill `MMQ` vs `rocBLAS` (`mmq.cu`):**
  - `Q8_0`: route `ne11 > 64` to `dequant + rocBLAS` (`+9%..24.5%` prefill).
  - `Q6_K`: route `ne11 > 128` to `rocBLAS` (`Q6_K MMQ` loses `-82 t/s`).
  - `Q5_K`: **keep on `MMQ`** (`occupancy=4`); `Q5_K -> rocBLAS` regresses `-44 t/s` even with `ROCBLAS_TUNE=1`.
  - `rocBLAS` output dtype: **keep `F16` output + `convert_unary_cont_vec4`** (`GGML_RDNA3_ROCBLAS_F32_OUT=1` regresses `-27.7%`).
  - Offline 44-shape Tensile solution tuning (`GGML_RDNA3_ROCBLAS_TUNE=1`): `+3.7%` prefill.
  - Fused `gate+up+GLU` in `MMQ` (`GGML_RDNA3_FUSE_MMQ_GLU=1`): `+1.3%..2.2%` prefill (`IQ3_S`/`IQ3_XXS` included).
- **Decode `MMVQ` & `mmq_few` (`B = 1..8`):**
  - `Q5_K` `mmq_few_wmma` `min=2` and `Q6_K` `min=5` are optimal at `B=4` (`Q6_K min=4` regresses `-11 t/s`).
  - `GGML_RDNA3_MMVQ_B4_WIDE=1`: `nwarps=2` (`Q6_K`), `nwarps=4` (`Q8_0`), `rpb=1` at `B=2..4` (`B=3 +5.5%`, `B=4 +1.34%`).
  - **Do NOT enable `GGML_RDNA3_FUSE_MMVQ_SCALE=1`:** Fusing `dst_scale` into `mul_mat_vec_q` increases VGPR pressure and regresses `-2.42 t/s`.
  - Use `b128` (`16 B`) header loads, `__builtin_nontemporal_load` for streamed KV/GDN state, and DPP (`quad_perm` / `row_half_mirror` / `row_ror_8`) + `ds_swizzle` (`SWAP16`) for wave32 reductions.
- **HIP Graphs (`GGML_HIP_GRAPHS=ON`):**
  - Keep default **`GGML_CUDA_GRAPH_CHUNK_SIZE=512`** at populated `64K/128K` (`chunk=0` stalls AQL ring `-21%`; `chunk=128` wins at `d=0` but regresses `-3.3 t/s` and `+34 MiB` at `64K/128K`).
  - Use 16-entry shape-hashed multi-graph pool (`GGML_RDNA3_MULTI_GRAPH=1`).
- **Telemetry & Clocks (Linux AMDGPU):**
  - VRAM/GTT: `/sys/class/drm/card*/device/mem_info_vram_used` and `mem_info_gtt_used` (baseline GTT `~170 MiB`).
  - GDDR6 uses **EDC error retry**: above stable `MCLK` (`~1350–1375 MHz` typical), bandwidth drops silently without visual artifacts — always verify raw streaming BW elasticity `e_mclk >= 0.8`.
  - Power profile `5 (COMPUTE)` improves responsiveness under bursty decode; raising PPT `253 -> 282 W` yields `e_power = 0.27` decode / `0.40` prefill (`-6.4% tok/J`).
