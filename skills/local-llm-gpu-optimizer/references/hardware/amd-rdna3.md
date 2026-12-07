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
  - Use `b128` (`16 B`) header loads, `__builtin_nontemporal_load` for streamed KV/GDN state, and DPP (`quad_perm` / `row_half_mirror` / `row_ror_8`) + `ds_swizzle` (`SWAP16`) for wave32 reductions. For half-warp `Q6_K` mega-fusions (`rdna3_hc_up_pre_q6_K`), `warp_reduce_sum<16>` (hardware DPP `1→2→4→8`) matches `warp_reduce_sum<32, true>` 0-ULP and saves 5 VGPRs vs `__shfl_xor_sync`.
- **HIP Graphs (`GGML_HIP_GRAPHS=ON`):**
  - Keep default **`GGML_CUDA_GRAPH_CHUNK_SIZE=512`** on large graphs (`> 1024` nodes): `chunk=0` triggers a quadratic ROCclr `hipGraphInstantiate` stall (`263.6 ms` × 2 vs `27 ms` at `CHUNK=512`, `-22.4 t/s`); collapse only small draft graphs (`<= 1024` nodes) to 1 chunk.
  - Use a 32-slot LRU graph pool (60s TTL, in-place `prev_properties_changed` KV-bucket updates → `0` eager fallbacks). Hash `GGML_TENSOR_FLAG_OUTPUT` nodes across the last 64 nodes of `ggml_cuda_graph_get_key` and use `n_pad = 512` (`kpool_pad = 128`) with block-level `-INFINITY` early-skip in `lightning_indexer_kernel_qsa_rows` to achieve `0` mid-generation rebuilds (`128/128` hits).
  - Always guard decode-only `add_alloc_dep` edges with `ne[1] <= 8` so prefill memory layout is preserved; check `mode == GGML_ROPE_TYPE_VISION` (never bitwise `&`, which collides with `MROPE`/`IMROPE`).
  - Real unprofiled inter-kernel dispatch gap on `gfx1100` is **`~1.1 µs`** (`roctracer` inflates this to `~3.15 µs` and exaggerates non-graph host HIP calls).
  - Keep `HSA_ENABLE_SDMA` at default (`=0` regresses P95 by `+2.1 ms`); coalesce pre-graph small H2D copies into a pinned `hipHostMalloc` slab + in-graph compute scatter (`rdna3_batched_d2d_copy`).
  - For 0-ULP fusion parity: match `norm.cu`'s contiguous `float4` lane grouping and `quantize.cu`'s `d = amax / 127.0f`, `q = roundf(y / d)`, `ds = make_half2(d, d * sum_q)`.
  - `80 MiB` Infinity Cache holds a full layer's active MoE experts (`~35 MB` at `B=4`), so `mul_mat_vec_q_moe` sustains `590–678 GB/s` (87–99% STREAM) and beats WMMA-padded grouped `MMQ` (`+1.86 ms/step` slower at `B=4`).
  - **Atomic last-block beats `hipLaunchCooperativeKernel` in ROCm 7.x HIP Graphs:** Multi-WG → single-WG reductions (`rdna3_moe_router_topk_256`, compact Top-K) using `glc` (`__HIP_MEMORY_SCOPE_AGENT`) + `ACQ_REL` atomic counter save `-291 µs/step`, whereas `hipLaunchCooperativeKernel` + `grid.sync()` incurs a `+12.5 µs`/site ROCclr GWS/CP drain (`+1.004 ms/step` across 80 sites).
  - **Direct PCIe mapped shader reads (`hipHostMallocMapped | WriteCombined`) lose to SDMA burst + VRAM scatter** on unprofiled latency (`+39 µs` med / `+553 µs` P95 for `70+37 KB`), while zero-VRAM `16 MiB` chunked mapped staging for async checkpoint batching (`ggml_cuda_batch_copy_kernel`) wins decisively (`322 → 0` sync D2H, `-122 ms`).
  - **Sparse Long-Context Attention (`QSA` on `gfx1100`):** Keep `fattn-vec` gated at `K->ne[1] > 2048` (WMMA `fattn-mma-f16` wins below 2048). For QSA, fuse indirect NT `Q5_0` loads into the indexer (`95 VGPR`, protects 80 MiB Infinity Cache), emit compact `kv_rows` via multi-WG atomic last-block Top-K (skip dense `-INFINITY` mask fill and skip LDS bitonic sort when the active `~1.34 MB` KV set already fits in L2/IC), and consume `kv_rows` with an LDS-cooperative GQA=8 `Q5_0/Q4_0` sparse FA kernel (`84 VGPR / 0 B spill`, `6.8×` faster at 120K).
- **Telemetry, VRAM Safety & Clocks (Linux AMDGPU):**
  - VRAM/GTT: `/sys/class/drm/card*/device/mem_info_vram_used` and `mem_info_gtt_used` (healthy GTT `~75–150 MiB`). Under `--fit off` + `NO_VMM=1`, overflowing 20 GiB physical VRAM on RX 7900 XT (especially with a desktop compositor active) triggers a hard AMDGPU reset — keep peak VRAM **≤ 19.5 GiB** (e.g. `DFlash2-Q6_K` `320 MiB` over `Q8_0` `405 MiB` at 120K, and `-np 2 --kv-unified -c 131072` ceiling for multi-agent serving).
  - GDDR6 uses **EDC error retry**: above stable `MCLK` (`~1350–1375 MHz` typical), bandwidth drops silently without visual artifacts — always verify raw streaming BW elasticity `e_mclk >= 0.8`.
  - Power profile `5 (COMPUTE)` improves responsiveness under bursty decode; raising PPT `253 -> 282 W` yields `e_power = 0.27` decode / `0.40` prefill (`-6.4% tok/J`).
