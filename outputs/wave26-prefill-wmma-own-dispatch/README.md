# Wave 26 — RDNA3 Prefill WMMA Stack (`#94`) + Direct HSA AQL `OwnDispatch` & `KACQ` (`#95`)

**Hardware:** AMD Radeon RX 7900 XT (20 GiB GDDR6, `gfx1100`, ROCm/HIP 7.x, Linux)  
**Target Model:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`, `K=q5_0 / V=q4_0`, `-ub 512`)  
**Draft Stack:** `Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf` + `vocab_remap_98304_v5.bin` + `Adaptive-K (2..5, T=1.2)`  
**`llama.cpp` Branch:** [`coutinhomarco/llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3) `rdna3-opt` (`7bba9fc0d` [#94] → `3878a89d5` [#95])  
**Tracked Issues:** [#94](https://github.com/coutinhomarco/rdna3-customkernel/issues/94) (closed), [#95](https://github.com/coutinhomarco/rdna3-customkernel/issues/95) (closed)

---

## 1. Part A — RDNA3 Prefill WMMA Stack (`7bba9fc0d`, Issue `#94`)

1. **Chunked BF16 WMMA GDN (`gated-delta-net-chunked-bf16-gfx11.{cu,cuh}`):**
   - `GGML_RDNA3_GDN_CHUNKED_BF16=1` (default on `RDNA3_0`), strictly prefill (`n_tokens >= 64`, `K == 1`, `S_v == 128`, `!kda && !keep_rs && !src_pend && !pro && fg.ba == nullptr`).
   - `GDN_BF16_NW=16` launches cleanly on RX 7900 XT with `0` resource-fallback warnings.
2. **Dense-only MMB (`mmb.{cu,cuh}`):**
   - `GGML_RDNA3_MMB=1` (default on `RDNA3_0`), `GGML_RDNA3_MMB_MIN_T=512`, `mmb_dense_kernel` (`128×256` for `big = Q4_K && M >= 4096 && K >= 2048`, non-spilling `128×128` otherwise) + per-graph bounded-LRU BF16 activation cache with unconditional `rdna3_mmb_invalidate_node` range invalidation and per-context teardown (`ggml_cuda_mmb_destroy_ctx`).
   - **Per-type tuning:** On `Qwen4-35B-A3B-GSQ-RCO-IQ3_S`, dense matrices span `Q5_K`/`Q4_K`/`IQ4_XS` (non-WMMA `dp4a` `MMQ` in stock) and `Q8_0`/`Q6_K`/`BF16` (`rocBLAS` in stock). Because `rocBLAS` beats `MMB` on `Q8_0`/`Q6_K`/`BF16` on `gfx1100`, Stage 1 A/B locked `GGML_RDNA3_MMB_{Q8_0,Q6_K,BF16W}=0` defaults so `MMB` accelerates `Q4_K`/`Q5_K`/`IQ4_XS` without regressing `rocBLAS`.
3. **FA Anti-Spill `q_lds` (`fattn-mma-f16.cuh`):**
   - `DKQ=256, ncols=32 -> nthreads=128`; `DKQ=256, ncols=64, ncols2=2..4 -> Q_in_reg=false + __builtin_amdgcn_sched_barrier(0)`; `DKQ=512 -> Q_in_reg=false` (`ncols2=8` kept on `Q_in_reg=true`).

### Stage 1 Per-Type Prefill A/B (`63.3K` & `120K`, RX 7900 XT)

| Config | `63.3K` Prefill | `63.3K` Decode | `120K` Prefill | `120K` Decode | `REAL-12` |
|---|---:|---:|---:|---:|---:|
| `S1_off` (`0/0`) | `3,062.63 t/s` | `240.04 t/s` | `2,927.65 t/s` | `258.18 t/s` | `238.91 t/s` (`12.01 ms`) |
| `S1_gdn` (GDN only) | `3,107.13 t/s` | `256.46 t/s` | `2,933.73 t/s` | `273.45 t/s` | `240.19 t/s` (`12.01 ms`) |
| `S1_both` (MMB on all types) | `2,981.42 t/s` | `249.13 t/s` | `2,831.71 t/s` | `261.74 t/s` | `237.20 t/s` (`11.99 ms`) |
| **`S1_mmb_noq8q6bf16`** (`Q4_K/Q5_K/IQ4_XS` only) | **`3,119.90 t/s`** | **`290.18 t/s`** | — | — | — |

---

## 2. Part B — Direct HSA AQL `OwnDispatch` + `GGML_RDNA3_KACQ()` (`3878a89d5`, Issue `#95`)

1. **Direct Queue Replay + In-Kernel Acquire (`rdna3-own-dispatch.{cuh,cu}`, `rdna3-kacq.cuh`):**
   - Captures repeated kernel-only HIP graph chunks directly from the stream's HSA AQL queue (`16,384` packets) and replays cached packets with `HSA_FENCE_SCOPE_NONE` wherever the HSACO prologue scan confirms `GGML_RDNA3_KACQ()` (~32 decode/verify kernels instrumented, including `mmvq`, `mmq-few`, `mmvf`, `topk-moe`, `quantize`, `gated_delta_net`, `fusion`, `rope`, `fattn-qsa-gqa8`, `set-rows`, `getrows`, `convert`, `fattn-common`, `norm`, `unary`, `top-k-mask`).
   - Controlled by `GGML_RDNA3_OWN_DISPATCH` (default `1` on `RDNA3_0`), `GGML_RDNA3_OWN_DISPATCH_LOG` (default `0`), and `GGML_RDNA3_OWN_DISPATCH_NO_DROP_ACQ` (default `0`).
2. **COv4 Tensile `kernarg` & SDMA/Event Ordering Fixes:**
   - **COv4 Tensile fix:** `rocBLAS` Tensile kernels (`Cijk_Alik_Bljk_HB_*` in the 56-node draft prefill graph) use Code Object v4 where `kd + 8 == 0` while `.kernarg_segment_size == 128`. `refresh_loader_symbols()` queries `HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE` via `hsa_ven_amd_loader`, uses `std::max(kd_ka, sym_ka)`, restricts `GGML_RDNA3_KACQ_MAGIC` strictly to COv5 HIP kernels (`kd_ka >= 256 + 8 && ka == kd_ka`), and fails closed in `snap_args()` if `k.karg == 0` with non-null `kernarg_address`.
   - **SDMA / cross-stream fence:** `mark_stream_dirty()` + `flush_stream_dirty()` (1×1 fence kernel before `snap()` and `replay()`) flushes pending `cudaMemcpyAsync`, `cudaMemcpy2DAsync`, `cudaStreamWaitEvent`, and fallback `cudaGraphLaunch` dependencies onto the compute queue before direct AQL submission.

### `OwnDispatch` Capture Stats & 0-ULP Greedy Parity (`temperature=0`, `n_predict=128`)

- **63K Capture Log (`verify_63k_od`):** `257` chunks captured, `1` safe fallback (`56`-node draft prefill), **`3.57%` `keeps acquire`** (`578 / 16,191` packets; `rdna3_flash_attn_qsa_gqa8_q5_0_q4_0`, `rdna3_qsa_combine_256`, and `rdna3_indexer_topk_mask_kernel` all drop packet acquire), `0` faults.

| Context & Prompt | `OWN_DISPATCH=0` (`sha256`) | `OWN_DISPATCH=1, CHUNK=512` | `OWN_DISPATCH=1, CHUNK=0` |
|---|---|---|---|
| `8K` (`cpp`) | `cff488268545150e` (`153.99 t/s`) | `cff488268545150e` (**EXACT_0_ULP_MATCH**, `152.02 t/s`) | `cff488268545150e` (**EXACT_0_ULP_MATCH**, `143.61 t/s`) |
| `8K` (`ptbr`) | `139cdf8efed5195a` (`169.88 t/s`) | `139cdf8efed5195a` (**EXACT_0_ULP_MATCH**, `172.87 t/s`) | `139cdf8efed5195a` (**EXACT_0_ULP_MATCH**, `162.42 t/s`) |
| `63K` (`coding_63k`) | `f95d293c59e26b22` (`116.15 t/s`) | `f95d293c59e26b22` (**EXACT_0_ULP_MATCH**, `118.46 t/s`) | `f95d293c59e26b22` (**EXACT_0_ULP_MATCH**, `113.86 t/s`) |

---

## 3. Final 4-Way Unprofiled RX 7900 XT A/B (`#94` + `#95`)

| Config (`CHUNK_SIZE`) | `63.3K` PP / Dec (`ms/step`) | `120K` PP / Dec (`ms/step`) | `REAL-12` Dec (`AL`, `ms/step`) | Peak VRAM / GTT |
|---|---|---|---|---|
| `W26_base_off` (`0/0/0`, `512`) | `3,080.84` / `257.31` (`12.94 ms`) | `2,920.98` / `260.26` (`12.39 ms`) | `230.85 t/s` (`2.811`, `12.06 ms`) | `17,277–18,026 MiB` / `96.1–98.1 MiB` |
| `W26_item1` (`#94` on, `512`) | `3,110.44` / **`286.37`** (`12.86 ms`) | `2,934.69` / `271.89` (`12.40 ms`) | `228.01 t/s` (`2.778`, `12.07 ms`) | `17,288–18,043 MiB` / `96.1 MiB` |
| **`W26_item1_2`** (`#94`+`#95`, **`512` default**) | `3,093.47` / `273.59` (`12.93 ms`) | `2,939.22` / **`279.08`** (**`12.13 ms`**) | **`238.68 t/s`** (`2.832`, **`11.76 ms`**) | `17,344–18,046 MiB` / **`86.1–94.1 MiB`** |
| `W26_item1_2_chunk0` (`#94`+`#95`, `0`) | **`3,113.71`** / `282.51` (`13.57 ms`) | **`2,939.95`** / `264.93` (`12.42 ms`) | `225.17 t/s` (`2.884`, `12.70 ms`) | `17,291–18,050 MiB` / `88.1–94.1 MiB` |

### `REAL-12` Per-Group Breakdown (`W26_base_off` → `W26_item1_2`)

- `coding_long`: `243.3 t/s` (`12.28 ms`) → **`258.7 t/s` (`11.92 ms`)**
- `omp`: `218.5 t/s` (`12.06 ms`) → **`232.2 t/s` (`11.80 ms`)**
- `pt_br`: `223.3 t/s` (`11.78 ms`) → **`226.0 t/s` (`11.40 ms`)**
- `reasoning_long`: `258.2 t/s` (`12.43 ms`) → `257.2 t/s` (**`12.25 ms`**)

**Verdict:** Keep `GGML_CUDA_GRAPH_CHUNK_SIZE=512` as default alongside `GGML_RDNA3_GDN_CHUNKED_BF16=1`, `GGML_RDNA3_MMB=1` (with `Q8_0`/`Q6_K`/`BF16W` `0`), and `GGML_RDNA3_OWN_DISPATCH=1`. `W26_item1_2` delivers **`11.76 ms/step` (`238.68 t/s`)** on `REAL-12`, **`279.08 t/s` (`12.13 ms/step`)** on `120K`, `0-ULP` parity, and `0` GTT spill (`86.1–94.1 MiB`).

---

## Artifacts
* [`data/wave26_all4_summary.json`](data/wave26_all4_summary.json) — Merged 4-way final RX 7900 XT A/B summary (`W26_base_off`, `W26_item1`, `W26_item1_2`, `W26_item1_2_chunk0`).
* [`data/stage1_ab_summary.json`](data/stage1_ab_summary.json) & [`data/S1_mmb_noq8q6bf16_63k.json`](data/S1_mmb_noq8q6bf16_63k.json) — Stage 1 `#94` per-type prefill A/B JSONs.
* [`data/`](data/) — All raw `W26_*` and `S1_*` JSONs across `63K`, `120K`, and `REAL-12`.
