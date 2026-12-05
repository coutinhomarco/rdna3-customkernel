# Hardware Sheet: Apple Silicon (M1–M4+, Metal Unified Memory)

> **Scope:** Architecture-specific rules for Apple Silicon unified-memory GPUs using `ggml-metal`.

## 1. Execution & Memory Hierarchy
- **SIMDgroup:** `32` lanes; native `simdgroup_matrix` (`8×8` FP16/BF16) and Metal 3/4 fast `simd_sum` / `simd_shuffle_xor`.
- **Unified Memory:** CPU and GPU share physical LPDDR5/LPDDR5X memory (`100–800 GB/s` depending on base/Pro/Max/Ultra SKU) — zero PCIe copy penalty for CPU-resident tables (e.g., PLE), so host-split overhead is mostly synchronization/encoding rather than PCIe DMA!
- **Wired Memory Ceiling:** macOS caps GPU wired memory (~66–75% of RAM by default; configurable via `sysctl iogpu.wired_limit_mb`). Exceeding the wired cap causes silent macOS memory compression / SSD swap — always monitor `vm_stat`, `memory_pressure`, and swap bytes!

## 2. Backend-Specific Checks
- **Profiling & Telemetry:** Use Xcode Instruments (Metal System Trace / GPU Counters) for kernel timelines and `powermetrics --samplers gpu_power` for real GPU watts & effective frequencies (`tok/J` and elasticity).
- **Command Buffer & Fusion:** Metal command-buffer encoding overhead is low when batched, but tiny elementwise chains still pay memory round-trips across unified memory; prioritize reducing compulsory bytes (`b128` / `float4` coalescing, fused norms/activations, FlashAttention).
- **Quantization:** High memory bandwidth efficiency on `Q4_0`/`Q4_K_M`/`Q6_K`/`Q8_0`; verify `simdgroup_mm` vs `mul_mv` batch crossover empirically per SKU (`M-base` vs `Max/Ultra` have very different ridge points).
