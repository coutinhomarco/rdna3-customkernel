# Hardware Sheet: NVIDIA GPUs (Turing–Blackwell, CUDA)

> **Scope:** Architecture-specific rules for NVIDIA CUDA backends (`sm_75` through `sm_100` / `sm_120`). Measure actual device ceilings before applying thresholds.

## 1. Execution & Memory Hierarchy
- **Warp Size:** `32` threads; register file `64K × 32-bit` registers per SM (max `255` regs/thread). Check register & spill counts with `nvcc --ptxas-options=-v` or Nsight Compute (`ncu`).
- **Tensor Cores:** Native `mma.sync` / `wgmma` (`sm_90+`) for FP16/BF16/FP8/INT8/FP4 (`sm_100+`). On Turing+ (`turing_mma_available`), `MMQ` is preferred over cuBLAS for most quantized formats.
- **Bandwidth & Caching:** Measure streaming read roof (`float4` / `ld.global.v4.u32`) on `>= 4× L2` (note Ada `sm_89` has large `32–96 MB` L2 which materially caches activations and small MoE routers).
- **Little's Law:** Typical GDDR6X/GDDR7/HBM3 round-trip latency `~250–400 ns`; verify active warps × in-flight `16 B` vector loads exceed `BW_eff × latency`.

## 2. Backend-Specific Checks
- **CUDA Graphs:** Generally much lower monolithic launch overhead than ROCm HIP; verify zero host syncs (`MUL_MAT_ID` fallback check `ggml_cuda_mul_mat_id_needs_sync`) and check `GGML_CUDA_GRAPH_DEBUG=1` for recapture/warmup resets.
- **Profiling & Telemetry:** Use `nsys` for timeline/launch gaps, `ncu` for hierarchical roofline (`SOL%`, L2 hit rate, stall reasons, warp occupancy), and `nvidia-smi --query-gpu=memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu --format=csv`.
- **VRAM Spill:** Watch unified/shared GPU memory fallback on Windows WDDM and Linux PCIe bar pressure (`nvidia-smi` process VRAM vs system RAM growth).
- **MMVQ Geometry:** `MMVQ_PARAMETERS_TURING` / `GENERIC` (`nwarps=4, rpb=2` for `B=2..4`) and `GB10` (`halve_iters` + `prefetch_l2`) already differ substantially from RDNA3 — never copy RDNA3 `nwarps=1` defaults to NVIDIA.
