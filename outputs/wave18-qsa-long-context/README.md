# Wave 18 — Eliminating the QSA Long-Context Knee (`d = 0 → 120K`) on RDNA3 (`gfx1100`)

Wave 18 profiles, attributes, and eliminates the **`+3.55 ms/step` (`63.3K`) / `+4.84 ms/step` (`120K`)** long-context decode latency knee on `Qwen4-35B-A3B-UD-IQ3_S` + `DFlash2-Q6_K-v2` (`K=3`, `K=q5_0 / V=q4_0`, RX 7900 XT 20 GB).

- **Base commit:** `71f3b5606` (Wave 17)
- **Final commit:** `dc278cf51` (`wave12-qwen4-opt`, 3 isolated commits: `WS-18C`, `WS-18D`, `WS-18B+A`)
- **Result:** Long-context target GPU growth from `d = 0 → 120K` collapsed from **`+4,091 µs` → `+451 µs` (`9.1×` reduction)** — bringing **`63.3K`** core average to **`245.40 t/s` (`+30.9%`, `12.28–12.43 ms/step`)**, **`120K`** core average to **`218.13 t/s` (`+27.5%`, `12.31–12.45 ms/step`)**, and **`d = 0`** reasoning past **`300.02 t/s`** (**`257.43 t/s`** core avg, **`4.55×`** Stock HIP).

---

## 1. Headline Benchmark Results (`Qwen4-35B-A3B-UD-IQ3_S` + `DFlash2-Q6_K-v2`, `K=3`, `n_predict=256`)

| Context | Metric | Wave 17 (`71f3b56`) | **Wave 18 (`dc278cf`)** | Delta | Speedup vs Stock/W6 |
|---|---|---:|---:|---:|---:|
| **`0K`** (64K ctx) | Core Avg (`coding / reason / tool`) | `254.45 t/s` | **`257.43 t/s`** | **`+1.2%`** | **3.90×** plain (`66.0`) |
| **`0K`** (64K ctx) | `reasoning` / `coding` / `tool_call` | `294.9 / 203.6 / 264.9` | **`300.02 / 205.45 / 266.81`** | `+5.2 / +1.9 / +1.9` | **4.55×** peak |
| **`0K`** (64K ctx) | Extended 5-workload avg (`+edit_copy, pt_br`) | `238.15 t/s` | **`243.48 t/s`** | **`+2.2%`** | — |
| **`63.3K`** (64K ctx) | Core Avg (`coding / reason / tool`) | `187.49 t/s` | **`245.40 t/s`** | **`+30.9% (+57.9 t/s)`** | **4.37×** vs W6 (`56.2`) |
| **`63.3K`** (64K ctx) | `coding / reasoning / tool_call` | `151.3 / 215.5 / 195.7` | **`207.24 / 293.05 / 235.92`** | **`+37.0% / +36.0% / +20.6%`** | — |
| **`63.3K`** (64K ctx) | Step latency (`coding` / `tool_call`) | `15.48 ms` | **`12.30 / 12.28 ms`** | **`-3.18 to -3.20 ms`** | — |
| **`63.3K`** (64K ctx) | Prefill (`pp`, `ub=512`) | `3,019 t/s` | **`3,039.3 t/s`** | **`+0.7%`** | — |
| **`120.0K`** (128K ctx) | Core Avg (`coding / reason / tool`) | `171.10 t/s` | **`218.13 t/s`** | **`+27.5% (+47.0 t/s)`** | **5.28×** vs W6 (`41.3`) |
| **`120.0K`** (128K ctx) | `coding / reasoning / tool_call` | `142.3 / 196.4 / 174.6` | **`191.49 / 240.78 / 222.13`** | **`+34.6% / +22.6% / +27.2%`** | — |
| **`120.0K`** (128K ctx) | Step latency (`coding` / `reasoning`) | `16.73 ms` | **`12.45 / 12.31 ms`** | **`-4.28 to -4.42 ms`** | — |
| **`120.0K`** (128K ctx) | Prefill (`pp`, `ub=512`) | `2,864 t/s` | **`2,890.6 t/s`** | **`+0.9%`** | **3.62×** vs W6 (`799`) |
| **`120.0K`** (128K ctx) | Peak VRAM / GTT | `20,018 / 80 MiB` | **`20,027 / 147 MiB`** | neutral (zero spill) | — |

---

## 2. Root-Cause Attribution & Before/After Kernel Breakdown

A read-only 5-point context ladder (`P0=47`, `P1=1.5K`, `P2=8.2K`, `P3=63.3K`, `P4=120.1K`) + `roctracer` HCC attribution ruled out `dflash2` (`0.00 µs/1K`, `SWA=2048`) and Infinity Cache eviction on MoE/HC (`+73 µs` @ 63K) and pinned the entire `+3.55 ms` / `+4.84 ms` knee to **four QSA bottlenecks**:

| Subsystem (10 QSA layers / cycle) | Wave 17 @ `63.3K` | **Wave 18 @ `63.3K`** | Wave 17 @ `120K` | **Wave 18 @ `120K`** | Speedup @ 120K |
|---|---:|---:|---:|---:|---:|
| **QSA Flash Attention** (`fattn-vec` → `rdna3_flash_attn_qsa_gqa8` + `combine_256`) | `2,912 µs` | **`441.6 µs`** | `3,190 µs` | **`468.2 µs`** | **`6.8×` (`-2,722 µs`)** |
| **QSA Top-K + Mask** (4-WG radix + dense `-INF` → multi-WG compact `hist+emit`) | `712 µs` | **`285.6 µs`** | `1,130 µs` | **`330.6 µs`** | **`3.4×` (`-799 µs`)** |
| **QSA Gather + Lightning Indexer** (`k_get_rows` F32 + `112 VGPR` → fused NT `Q5_0`, `95 VGPR`) | `483 µs` | **`188.7 µs`** | `900 µs` | **`316.7 µs`** | **`2.8×` (`-583 µs`)** |
| **Input H2D + Batched D2D** (`846 KB/step` → persistent device kpool + `32 B` range mask) | `78 µs` | **`21.1 µs`** | `141 µs` | **`23.3 µs`** | **`6.1×` (`-118 µs`)** |
| **Host `set_inputs` (`t_target_inp_ms`)** | `141 µs` | **`10.0 µs`** | `265 µs` | **`10.0 µs`** | **`26.5×` (`O(1)`)** |
| **Unprofiled `t_target_gpu_ms` (`coding`, `n=192`)** | `13.675 ms` | **`10.794 ms`** | `14.651 ms` | **`10.927 ms`** | **`-3.724 ms`** |
| **Unprofiled `step_total_ms` (`coding`, `n=192`)** | `15.892 ms` | **`12.261 ms`** | `16.831 ms` | **`12.473 ms`** | **`-4.358 ms`** |

---

## 3. Isolated Workstream Commits

### Commit 1 — `WS-18C` (`1d7231853`, `GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0=1`)
- Fused `GET_ROWS(k_storage[Q5_0], pool_cells) + RESHAPE + FILL(const_w) + LIGHTNING_INDEXER` into indirect `lightning_indexer_kernel_qsa_rows<8, 64, TYPE_K, NQ, true, true>` with 2-byte-aligned `__builtin_nontemporal_load` (`dequantize_q5_0_nt_f4`).
- Eliminated `154 MB/step` of `5.8×` `Q5_0 → F32` scratch writes (`-167 to -277 MiB` VRAM!) and interchanged `k` outer / `b` inner loop to drop register pressure from **`112 → 95 VGPR`** (`≤ 96` 16-wave/SIMD32 cliff, `0 B` spill).
- A/B validated: NT loads beat L1-cached `Q5_0` loads by `-32 µs` @ 63K / `-46 µs` @ 120K by protecting the 80 MiB Infinity Cache for downstream MoE/HC weights.
- **Verification:** 4/4 exact 0-ULP SHA-256 parity across `P0/P2/P3/P4` + 3/3 `verify_ws1_ws2.py` parity.

### Commit 2 — `WS-18D` (`abb5f998f`, `GGML_RDNA3_PERSISTENT_KPOOL_META=1`)
- Allocated persistent device-resident `dev_pool_cells` (`I32 [cap]`) and `dev_pool_idxs` (`I32 [kpool, cap]`, `0.64 MiB` @ 128K) updated asynchronously (`ggml_backend_tensor_set_async`) on only dirty `[u_lo, u_hi)` delta pools (`set_s = 0`).
- Replaced dense `F16 [n_pool, B]` `pool_mask` with a `32 B` analytic `I32 [2, B]` `[p0, p1)` causal range mask (`RANGE_MASK=true` in `lightning_indexer_kernel_qsa_rows`, `95 VGPR / 0 B spill`).
- Replaced `O(N)` `is_rep` scan with an `O(need)` non-rep order-mode formula, added `common_speculative_needs_prompt()` to skip `480 KB/step` prompt vector copies for `draft-dflash2`, parallelized `rdna3_batched_d2d_copy` across `256` threads / `16 KB` chunks (`10 VGPR / 0 B spill`), and skipped intervening `GGML_OP_VIEW` nodes between `TOP_K` and `TOP_K_MASK` so all 10/10 QSA layers fuse.
- **Verification:** `t_target_inp_ms` flattened from `141 / 265 µs → 10.0 µs` (`O(1)` across `0 → 120K`), `pre_graph` flattened from `742 / 482 µs → 134–145 µs`, 4/4 exact 0-ULP SHA-256 parity + 3/3 `verify_ws1_ws2.py` parity.

### Commit 3 — `WS-18B + WS-18A` (`dc278cf51`, `GGML_RDNA3_SPARSE_TOPK_COMPACT=1`, `GGML_RDNA3_SPARSE_FA_GQA8=1`)
- **`WS-18B` (Multi-WG Parallel Compact Top-K):** Replaced the 4-WG dense `-INFINITY` mask scatter (`960 KB/layer`) with a 2-kernel HIP-graph-safe pipeline (`rdna3_qsa_topk_hist_kernel` + `rdna3_qsa_topk_emit_kernel`, `G=32 × B = 128` WGs, zero `hipLaunchCooperativeKernel`, RDNA3 `glc`/`ACQ_REL` atomic last-block + self-zeroing state, zero-bin warp ballot, LDS `s_tk[2048]` cache, exact `(key DESC, pool_idx ASC)` tie-breaking + degenerate `n_ties > 4096` fallback) writing compact `kv_rows[B][2064]` + `kv_count[B]` into a `1.45 MiB` persistent `rdna3_qsa_sparse_buf`.
- **`WS-18A` (RDNA3 Indirect-`kv_rows` GQA=8 `Q5_0/Q4_0` Sparse Flash Attention):** Custom `fattn-qsa-gqa8.cuh` kernel (`grid=(split_k=16, H_kv=2, B)`, `block=(32, 8)` = 1 Wave32 per Q-head) cooperatively loads & dequantizes `T=8` indirect `Q5_0` K and `Q4_0` V rows into bank-conflict-free `s_k[8][8][32] + s_v[8][8][32]` (`16 KB` LDS) and computes exact FP32 Q·K and P·V (eliminating `fattn-vec`'s `16×` GQA redundancy, `7×` masked-K scan waste, `256 VGPR` cliff, and `Q8_1` query quantization error) followed by `rdna3_qsa_combine_256`.
- **Register & Spill Audit (`llvm-readobj --notes`):**
  - `rdna3_flash_attn_qsa_gqa8_q5_0_q4_0`: **`84 VGPR`**, `42 SGPR`, `16,384 B LDS`, **`0 B spill`** (full 16 waves/SIMD32)
  - `rdna3_qsa_combine_256`: **`32 VGPR`**, `18 SGPR`, `256 B LDS`, **`0 B spill`**
  - `rdna3_qsa_topk_hist_kernel`: **`29 VGPR`**, `42 SGPR`, `16,384 B LDS`, **`0 B spill`**
  - `rdna3_qsa_topk_emit_kernel`: **`33 VGPR`**, `85 SGPR`, `12,340 B LDS`, **`0 B spill`**
- **Standalone GPU Unit Tests (`tools/test_w18ba.hip`):**
  - 9/9 Top-K cases (`N=64..32768`, heavy exact ties, degenerate all-zeros, all `-INF`) × 5 HIP Graph replays: **0 mismatches**.
  - 7/7 Sparse Flash Attention cases (`B=1..4`, `n_active=0..2051`): **`max_abs_err = 2.86e-08`** vs FP64 CPU reference.
- **Rejected Micro-Opt:** Adding a 66-barrier LDS bitonic sort on the 2,048 emitted `kv_rows` added `+225 µs/step` unprofiled (`12.47 → 12.68 ms` @ 120K) because the `1.34 MB` unique active KV working set already fits in L2/Infinity Cache; reverted.

---

## 4. Contents

- `patches/`: `0001` (`WS-18C`), `0002` (`WS-18D`), `0003` (`WS-18B+A`) over Wave 17 (`71f3b5606`)
- `data/`: `w18_short_k3.json`, `w18_60k_k3.json`, `w18_120k_k3.json`
- `tools/`: `run_w18_full.sh`, `test_w18ba.hip`, `run_w18_profile.py`, `analyze_w18.py`, `plot_full_journey.py`
- [docs/full_journey_from_stock_hip.png](../../docs/full_journey_from_stock_hip.png): Complete Stock HIP → latest wave progression chart
