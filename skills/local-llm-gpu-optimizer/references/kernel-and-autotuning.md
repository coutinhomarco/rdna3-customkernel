# Kernel Optimization, Multi-Fidelity Autotuning & ISA Auditing

Use this reference when an operator's `io_efficiency` or `time_efficiency` is below `80%` and fusion alone cannot eliminate it.

---

## 1. Generalized Kernel Autotuning Search Space

Key tunable dimensions per operator family:
- **GEMV / MatVecQ (`B = 1..8`):** `nwarps`, `rows_per_block`, `vdr` (values per thread/read), `vector_width` (`b64`/`b128`), `small_k` threshold, `use_mmq_few` cutoff, non-temporal streaming loads.
- **GEMM / MMQ (`B > 8`):** `tile_m (I)`, `tile_n (J)`, `tile_k`, `nthreads`, `occupancy`, LDS layout/padding, `use_blas` crossover threshold, fused `gate+up+GLU` MMA.
- **Attention / Indexer:** `warps_per_block`, `kv_tiles`, query register residency vs LDS, split-K threshold, tile-skipping threshold (`experimental` vs `strict`).

### Choosing the Search Strategy
- **Space `<= 150` feasible configs:** Use **exhaustive grid search** with static pruning (stronger and simpler than black-box optimizers).
- **Space `150..2000` configs:** Use **Successive Halving / Hyperband** or **Latin Hypercube + Bayesian Optimization (TPE)**.
- **BLAS libraries (rocBLAS/Tensile, cuBLASLt):** Run offline per-shape solution sweeps across the model's exact `(M, N, K, dtype)` table and cache winning solution indices keyed by `(gpu_arch, driver_ver, blas_ver, shape)`.

---

## 2. Static Compiler Pruning & Occupancy Rules

Before benchmarking any kernel variant:
1. Reject configs violating ISA constraints, max threads/block, LDS capacity, alignment (`16 B` for `float4`/`b128`), or tensor divisibility.
2. Inspect compiler metadata (`--save-temps`, `llvm-objdump`, `nvcc --ptxas-options=-v`, or code-object `.vgpr_count` / `.private_segment_fixed_size`):
   - **Zero scratch spills (`private_segment_fixed_size == 0`)** is a hard gate for inner-loop MatVec/MoE kernels! (A runtime-indexed accumulator array `tmp[r][m]` that spills to scratch can regress throughput `4×`.)
   - **Never chase occupancy blindly:** Compare against Little's Law in-flight bytes (`bounds-and-physics.md`). Dropping from 16 to 12 waves/SIMD to avoid spills or widen loads often *wins*; dropping from 12 to 8 waves/SIMD on a latency-exposed kernel usually *loses*.
   - **Guard fused-kernel VGPR bloat:** Adding fusion branches (`has_fusion = true`) inside a hot `MatVecQ` template can push VGPRs over an occupancy cliff and lose net throughput (e.g., `FUSE_MMVQ_SCALE=1` lost `-2.42 t/s` on RDNA3 despite cutting 80 launches/step).

---

## 3. Staged Multi-Fidelity Evaluation Pipeline

Filter candidates cheaply before running expensive populated-context benchmarks:
1. **Stage 1 — Compile & Resource Gate:** Zero warnings, zero scratch spills, verified VGPR/LDS tier.
2. **Stage 2 — Numerical Unit Test:** Standalone GPU vs `f64` CPU reference (`max_abs_err <= 1e-6` for strict `F32`, exact `0 ULP` where required).
3. **Stage 3 — Isolated Shape Microbenchmark:** Pure operator latency at exact model `(M, N, K, B)` shapes (`llama-bench -p B -n 0 -r 8` — zero speculative acceptance variance!).
4. **Stage 4 — Populated Subgraph / E2E Benchmark:** Measure at `d=0`, `64K`, and `128K` with `scripts/stats_validator.py`.
5. **Stage 5 — Cache & Env-Gate:** Persist winning config behind a default-on env var; discard & log regressions.

---

## 4. Targeted ISA & Peephole Auditing

Instead of heavyweight whole-kernel SMT superoptimization, apply **bounded disassembly audits** on the top 2–3 inner loops:
- Verify wide loads (`global_load_b128`, `ld.global.v4.u32`) are actually emitted rather than split scalar loads.
- Verify hardware-native reductions (DPP / `ds_swizzle` on AMD; `__shfl_xor_sync` on NVIDIA) and prove bit-range bounds before substituting `__mul24` or branchless bitfield masks.
- Audit dual-issue / VOPD codegen hazards when upgrading compilers (e.g., RDNA3 `v_dual_*` same-parity VGPR bank check).
- Keep FMA ordering explicit (`__fmaf_rn` / `__fmul_rn` / `__fadd_rn`) when bit-exactness is required.
