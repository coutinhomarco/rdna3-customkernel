# Wave 11: VRAM Architecture, Sparse Execution, and Speculative Efficiency — Final Report

**Target Hardware:** AMD Radeon RX 7900 XT (`gfx1100`, 20,464 MiB VRAM), Ryzen 7 5700X, 31 GiB System RAM, Linux  
**Repository:** `/home/marco/Projects/llama.cpp-rocm` — branch `wave11-qwen4-vram` (commits `e7c36fa` shared scratch arena & `5691209` `Q8_0 -> rocBLAS` on `RDNA3.0`, over `rdna3-qwen4-opt` `91b50ae`)  
**Models Audited on Disk:**
- **Primary:** `Qwen4-35B-A3B-UD-IQ3_S` (`27.75 GiB` + `mmproj-F16.gguf` `857.6 MiB` → `mmproj-Q8_0.gguf` `582.4 MiB`)
- **Secondary:** `Qwen3.8-27B-UD-IQ4_XS` + `Qwen3.8-27B-DFlash2-Q4_K_M`
- **Unavailable on Disk (N/A):** `Inkling-2-Mini`, `Qwen3.6-35B-A3B` base model (`/home/marco/Projects/rdna3-customkernel` symlink target missing)

---

## 1. Initial Opportunity Matrix

| Experiment | Already Implemented | Previously Rejected | Applicable | Evidence | Priority |
|---|---|---|---|---|---|
| **Phase 0** VRAM Allocation Audit | No | No | Yes | `common_memory_breakdown_print` + `/sys/class/drm/card1/device/mem_info_vram_used` | P0 |
| **Exp D1** Independent Draft `n_ubatch` + MTP KV Quant | `--spec-draft-n-ubatch` in `arg.cpp`, unused by launchers | No | Yes | MTP `sched_reserve` `173.6 -> 50.1 MiB` (64K), `294.6 -> 93.2 MiB` (128K) | P0 |
| **Exp D2/D3** Shared Target & Drafter Scratch Arena | No | No | Yes | `ggml_gallocr` holds separate `vbuffer` per context (`174–498 MiB`) | P0 |
| **Exp A** Native Indexed QSA / Dense Mask Elimination | `use_sparse` in `fattn-common.cuh` still consumes dense `mask` | No | Yes | `qwen4exp.cpp:898` allocates `[n_kv, n_tokens]` F16 (`64/128 MiB`) + `[n_pool, n_tokens]` F32 (`32/64 MiB`) | P0/P1 |
| **Exp B** Compact QSA Indexer Cache | No (`indexer_kpool_row = 2`) | No | Conditional | `llama-memory-hybrid-idx.cpp:419` uses raw keys for `mem_idx_stale` regrouping | P1 |
| **Exp C** Bounded DFlash2 KV Allocation | **Yes (upstream)** | No | Closed | `q38_64k`: `15.62 MiB` (`2560` cells), `q38_128k`: `14.06 MiB` (`2304` cells) | Closed |
| **Exp F** KV Precision & `mmproj-Q8_0.gguf` | `q5_0-q4_0` & `q4_0-q4_0` FA compiled | No | Yes | `mmproj-Q8_0` (`582.4 MiB`, `-275.2 MiB`) enables 64K+MTP `--vision-gpu` | P1 |
| **Exp G** Prefill Profiling & `MMQ` vs `rocBLAS` (`5691209`) | Decode-once MatVec only | No | **Yes** | `mul_mat_q` is `42.5%` of prefill; `Q8_0` (`11.1%`) `-> rocBLAS` (`ne11 > 64`) wins **`+9.0%`–`+24.5%`** | P1 |
| **Exp H** Compile-Time Grouped MoE (`M=2..4`) | No | Dynamic NVFP4 regressed 4× | Low ROI (Qwen4) | 256 experts, 8 active -> `<1.05×` reuse at `M=2..4` | P2 |
| **Exp I/L** Draft Vocab Shortlist & Greedy Argmax | VocabTrim / backend-sampling | Static 32K/64K regressed; backend-sampling neutral | Low ROI (Qwen4) | `output.weight` `398 MiB` (`~4.5%` of decode); host logits `0.95 MiB` | P2 |
| **Exp J** Reasoning-Aware Speculative Depth | No | No | **Yes** | Qwen4 `nmax=2` beats `nmax=3/4` on both reasoning (`+6.8%`) and coding (`+1.3%`) | P1 |
| **Exp K** Qwen4 MTP Indexer Optimization | No | No | Low ROI | Total MTP draft `dur(g)` is `17.2%` of decode; `blk.40` indexer `<2.5%` ceiling | P2 |
| **Exp M** Sparse Demand-Paged KV (Trace Sim) | No | No | Exploratory | Sim: `88–90%` hit rate at `128–256 MiB` budget, `0.05–0.06 ms/tok` PCIe LB | P3 |

---

## 2. Phase 0: Complete VRAM Allocation Ledger (`ROCm0`, `20,464 MiB` Total)

*(Measured with `llama-cli` + `/sys/class/drm/card1/device/mem_info_vram_used`; idle desktop VRAM `397–523 MiB`.)*

### 2.1 Qwen4-35B-A3B-UD-IQ3_S (`Host/CPU_Mapped` = `11,320 MiB` constant: `10,986.6 MiB` PLE + `333.4 MiB` `token_embd`)

| Allocation (MiB) | `64K MTP ub512` (Base) | `64K MTP ub256` | `64K No-MTP ub512` | `128K MTP ub512` (Base) | `128K No-MTP ub512` |
|---|---:|---:|---:|---:|---:|
| Target Weights (`ROCm0`) | `16,633.5` | `16,633.5` | `16,633.5` | `16,633.5` | `16,633.5` |
| MTP `blk.40` Weights (`Q4_K`) | `464.2` | `464.2` | `0.0` | `464.2` | `0.0` |
| Target KV (`10L`, `q5_0`/`q4_0` + rot) | `402.7` | `402.7` | `402.7` | `802.7` | `802.7` |
| Target Indexer KV (`10L`, `q5_0` + rot) | `112.5` | `112.5` | `112.5` | `222.5` | `222.5` |
| Target Recurrent / PLE (`40L`, `f32`) | `69.8` | `69.8` | `63.1` | `69.8` | `63.1` |
| Target Compute Buffer (`ROCm0`) | `313.0` | `229.6` | `313.0` | `571.2` | `571.2` |
| MTP KV + Indexer KV (`1L`, `f16` default) | `160.0` | `160.0` | `0.0` | `320.0` | `0.0` |
| MTP Compute + `h_nextn` (`ROCm0`) | `189.6` | `107.4` | `0.0` | `310.7` | `0.0` |
| **Peak Device-Wide VRAM** | **`19,465.8`** | **`19,300.1`** | **`18,513.8`** | **`20,287.0`** | **`19,209.3`** |
| **Reported Free VRAM (`breakdown`)** | **`1,568`** | **`1,734`** | **`2,480`** | **`518`** | **`1,730`** |

### 2.2 Qwen3.8-27B-UD-IQ4_XS + DFlash2 (`Q4_K_M`)

| Allocation (MiB) | `64K DFlash2 ub512` | `128K DFlash2 ub256` |
|---|---:|---:|
| Target Weights (`ROCm0`) | `12,821.8` | `12,821.8` |
| DFlash2 Draft Weights (`ROCm0`) | `1,079.6` | `1,079.6` |
| Target KV (`16L`, `q5_0`/`q4_0`) | `1,280.0` | `2,560.0` |
| Target Recurrent (`f32`) | `166.6` | `166.6` |
| DFlash2 KV (`5L`, `q5_0`/`q4_0`, bounded `2048+ub`) | `15.6` | `14.1` |
| Target Compute Buffer (`ROCm0`) | `460.0` | `646.0` |
| DFlash2 Compute Buffer (`ROCm0`) | `497.5` | `278.7` |
| **Peak Device-Wide VRAM** | **`17,286.2`** | **`18,531.3`** |
| **Reported Free VRAM (`breakdown`)** | **`3,624`** | **`2,376`** |

---

## 3. Experiment Ledger (A–M)

| Experiment | Model | Status | VRAM Delta | 64K Speed Delta | 128K Speed Delta | Correctness | Decision |
|---|---|---|---:|---:|---:|---|---|
| **Exp C** Bounded DFlash2 KV | Qwen3.8 | Audited | `0 MiB` (already `14.1–15.6 MiB`) | — | — | Exact | **Closed (already upstream)** |
| **Exp D1** `--spec-draft-n-ubatch 64` | Qwen4 | Tested | `-123.5 MiB` (64K) / `-201.5 MiB` (128K) MTP compute | `+5.2 t/s` (`104.3 -> 109.5`) | `+5.4 t/s` (`104.3 -> 109.7`) | **Bit-exact** | **Keep** |
| **Exp D2/D3** Shared Target/Draft Scratch (`e7c36fa`) | Qwen4 & Qwen3.8 | **Implemented** | **Qwen4:** `-174 MiB` (64K), `+94 MiB` free (128K `dub64`)<br>**Q3.8:** `-463.2 MiB` (64K), `-279.8 MiB` (128K) | Neutral/positive | Neutral | **7/7 Bit-exact** | **Keep (Committed `e7c36fa`)** |
| **Exp F1** MTP KV `q5_0/q4_0` (`+Exp D + dub64`) | Qwen4 | Tested | `-109 MiB` (64K) / `-218 MiB` (128K) (`128K free: 518 -> 1,162 MiB`) | `-11.8 t/s` (`109.5 -> 97.5`) | `-11.7 t/s` (`109.7 -> 98.0`) | Proposal-only (accept `0.456 -> 0.408`) | **Keep for 128K MTP** (headroom >1 GiB) |
| **Exp F2** Target KV `q4_0/q4_0` vs `q5_0/q4_0` | Qwen4 | Tested | `-40 MiB` (64K) / `-80 MiB` (128K) | Plain: `+55.5%` `pp512`, `+6.2%` `tg64`<br>MTP: `-3.2 t/s` (`109.4 -> 106.1`) | — | Diverges greedy & lowers MTP accept (`0.645 -> 0.568`) | **Optional** (`q5_0/q4_0` default) |
| **Exp F3** `mmproj-Q8_0.gguf` + `--vision-gpu` | Qwen4 | **Implemented** | `-275.2 MiB` (`857.6 -> 582.4 MiB`); 64K+MTP+GPU vision **`982 MiB` free** | `119.2 t/s` (vs crash on F16+ub512) | — | Quantized ViT (`Q8_0`) | **Keep for `--vision-gpu`** |
| **Exp J** Reasoning-Aware Depth (`nmax=2`) | Qwen4 & Qwen3.8 | Tested | `0 MiB` | **Q4:** Reason `+6.8%` (`107.2 -> 114.5`), Coding `+1.3%` (`98.5 -> 99.8`)<br>**Q3.8:** `nmax=4` best | — | Target authoritative | **Keep (`nmax=2` for Q4)** |
| **Exp A** Native Indexed QSA (Dense Mask Elim.) | Qwen4 | Audited | Recoverable: `96 MiB` (64K) / `192 MiB` (128K) @ `ub512` | — | — | Requires per-query `fattn-vec` + `fattn-mma` | **Deferred** (needs multi-file kernel op) |
| **Exp B** Compact QSA Indexer Cache | Qwen4 | Audited | Recoverable: `55–80 MiB` (64K) / `110–160 MiB` (128K) | — | — | Needs raw-key recompute on `mem_idx_stale` | **Deferred** (breaks arbitrary checkpoint regroup) |
| **Exp G** Prefill `MMQ` -> `Q8_0 rocBLAS` (`5691209`) | Qwen4 | **Implemented** | `0 MiB` | `ub=512`: **`+9.0%`** (`3,267 -> 3,562`)<br>`ub=256`: **`+17.7%`** (`2,555 -> 3,007`)<br>`ub=128`: **`+24.5%`** (`1,656 -> 2,062`) | `tg64` neutral (`86.5–86.8 t/s`) | Greedy `--temp 0` clean | **Keep (Committed `5691209`)** |
| **Exp H/I/K/L** MoE & Speculative Micro-opts | Qwen4 | Profiled | `0 MiB` | `<5%` Amdahl ceiling each (H: `<1.05×` MoE reuse on 256 exps; K: `<2.5%`; I/L: `~4.5%`) | — | — | **Closed (low ROI on Qwen4)** |
| **Exp M** Sparse Demand-Paged KV | Qwen4 | Trace Sim | `128–256 MiB` cache vs `800–1600 MiB` | `~88–90%` hit, `~0.05–0.06 ms/tok` PCIe LB | — | Exploratory | **Simulated only** |

---

## 4. Final Interleaved Comparisons (3-Repetition Medians, Greedy `--temp 0`)

### 4.1 Qwen4-35B-A3B (`UD-IQ3_S`, `q5_0`/`q4_0` Target KV)

| Metric | LC Wave 3 Baseline | Wave 11 | Delta |
|---|---:|---:|---:|
| **64K Coding (`llama-cli`, MTP)** | `103.15 t/s` | **`118.19 t/s`** | **`+14.6%`** |
| **64K Reasoning (`llama-cli`, MTP)** | `105.82 t/s` | **`116.39 t/s`** | **`+10.0%`** |
| **64K Free VRAM (text)** | `1,568 MiB` | **`1,726 MiB`** | **`+158 MiB`** |
| **64K + `--vision-gpu` (`1536` tok)** | *Crashed (OOM)* | **`982 MiB` free (`119.2 t/s`)** | **Now works** |
| **128K Coding (`llama-cli`, MTP)** | `109.21 t/s` | `106.50 t/s` | `-2.5%` |
| **128K Reasoning (`llama-cli`, MTP)** | `107.22 t/s` | **`112.87 t/s`** | **`+5.3%`** |
| **128K MTP Free VRAM** | `518 MiB` | **`1,162 MiB`** | **`+644 MiB` (>1 GiB)** |
| **128K MTP Peak VRAM** | `20,287.0 MiB` | **`19,510.6 MiB` delta** | **`~776 MiB` lower** |

### 4.2 Qwen3.8-27B (`UD-IQ4_XS` + `DFlash2-Q4_K_M`)

| Metric | Wave 10 Baseline (`share=0`) | Wave 11 (`share=1`) | Delta |
|---|---:|---:|---:|
| **64K Coding (`ub512`, 128 tok)** | `77.76 t/s` (cold) | `77.96 t/s` (cold) | `+0.3%` (Bit-exact) |
| **64K Free VRAM** | `3,606 MiB` | **`4,086 MiB`** | **`+480 MiB`** (`-463.2 MiB` peak) |
| **128K Coding (`ub256`, 128 tok)** | `78.38 t/s` (cold) | `78.29 t/s` (cold) | `-0.1%` (Bit-exact) |
| **128K Free VRAM** | `2,376 MiB` | **`2,656 MiB`** | **`+280 MiB`** (`-279.8 MiB` peak) |

---

## 5. Memory Savings Waterfall (Qwen4 `128K + MTP`)

```text
Baseline 128K + MTP (-ub 512, f16 MTP KV, separate scratch):   20,287.0 MiB peak  (518 MiB free)
  - Exp D1 (--spec-draft-n-ubatch 64):                           -201.5 MiB MTP compute
  - Target -ub 256:                                              -147.4 MiB Target compute
  - Exp D2/D3 (Shared Target/MTP Scratch Arena, e7c36fa):         -94.0 MiB (remaining MTP scratch)
  - Exp F1 (--spec-draft-type-k q5_0 --spec-draft-type-v q4_0):  -218.0 MiB MTP KV + Indexer KV
  ===============================================================================================
  Final 128K + MTP (measured):                                   19,510.6 MiB delta (1,162 MiB free)
```

---

## 6. Production Recommendations & Launchers

Updated [llm-hip-qwen4-64](file:///home/marco/.local/bin/llm-hip-qwen4-64) and [llm-hip-qwen4-128](file:///home/marco/.local/bin/llm-hip-qwen4-128):
- **Default 64K (`llm-hip-qwen4-64`):** CPU-offloaded vision (`mmproj-F16.gguf --no-mmproj-offload`) + MTP (`--spec-draft-n-ubatch 64 --spec-draft-n-max 2`) + Exp D shared scratch (`LLAMA_SHARE_DRAFT_SCRATCH=1` default).
- **64K GPU Vision (`llm-hip-qwen4-64 --vision-gpu`):** Uses [mmproj-Q8_0.gguf](file:///home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/mmproj-Q8_0.gguf) + `-ub 256` + `--image-max-tokens 1536` (`982 MiB` free VRAM).
- **128K (`llm-hip-qwen4-128`):** Uses `-ub 256` + `--spec-draft-n-ubatch 64 --spec-draft-n-max 2 --spec-draft-type-k q5_0 --spec-draft-type-v q4_0` (`1,162 MiB` free VRAM).
- **Fast Plain Prefill Option:** Pass `-ctk q4_0 -ctv q4_0 --no-mtp` when maximum prefill throughput is preferred over MTP.

---

## 7. Prefill Kernel Profiling & MMQ Optimization (`5691209`)

Full details and kernel tables: [`profiling_opt_report.md`](profiling_opt_report.md) · [`0001-cuda-hip-use-dequant-rocBLAS-for-Q8_0-on-RDNA3.0-whe.patch`](0001-cuda-hip-use-dequant-rocBLAS-for-Q8_0-on-RDNA3.0-whe.patch) · [`wave11-exp-d-shared-draft-scratch.patch`](wave11-exp-d-shared-draft-scratch.patch).

### 7.1 What Worked (`Q8_0` -> `dequant + rocBLAS` when `ne11 > 64` on `gfx1100`)
- **HIP Trace Finding (`pp512 @ d=0`, `libhip_trace.so`):** `mul_mat_q` accounted for **42.5%** (`224.19 / 527.37 ms`) of prefill GPU time, led by `mul_mat_q<(ggml_type)8, ...>` (`Q8_0`, `58.50 ms` / `11.1%` / `218` calls) and `Q5_K` (`54.35 ms` / `10.3%`).
- **Fix (`mmq.cu` `5691209`):** Route `GGML_TYPE_Q8_0` on `RDNA3.0` (`gfx1100`) to `dequant + rocBLAS` for `ne11 > 64` (keeping MMQ for `ne11 <= 64` and `n_experts >= 64`). Re-profiling confirmed `mul_mat_q<(ggml_type)8>` was completely eliminated (`MMQ/MatVec` `42.5% -> 35.2%`, `rocBLAS/GEMM` `41.63 -> 56.80 ms`).

| Workload (`Qwen4-35B-A3B-UD-IQ3_S`, `-ngl 99 -fa 1 -ctk q5_0 -ctv q4_0`) | Baseline | `Q8_0 -> rocBLAS` (`5691209`) | Delta |
|---|---:|---:|---:|
| `pp2048 @ d=0` (`-ub 512`, `r=5`) | `3,267.37 ± 26.13 t/s` | **`3,562.46 ± 26.68 t/s`** | **`+295.1 t/s` (`+9.0%`)** |
| `pp2048 @ d=0` (`-ub 256`, `r=5`) | `2,555.13 ± 14.64 t/s` | **`3,007.04 ± 29.12 t/s`** | **`+451.9 t/s` (`+17.7%`)** |
| `pp2048 @ d=0` (`-ub 128`, `r=3`) | `1,656.17 ± 8.75 t/s` | **`2,061.87 ± 15.78 t/s`** | **`+405.7 t/s` (`+24.5%`)** |
| `pp2048 @ d=0` (`-ub 64`, `r=3`) | `1,352.34 ± 2.05 t/s` | `1,344.96 ± 3.13 t/s` *(kept MMQ)* | `-7.4 t/s` (cutoff `<= 64`) |
| `tg64 @ d=0` | `86.50 ± 0.83 t/s` | `86.50–86.79 t/s` | Neutral |
| `pp512 @ d=16384` / `tg64 @ d=16384` | — | `1,923.94 ± 36.65` / `77.15 ± 0.69 t/s` | Verified |

### 7.2 What Did NOT Work (Rejected / Reverted in Qwen4 Campaign)

| Experiment / Hypothesis | Measured Result | Why / Disposition |
|---|---|---|
| `GGML_RDNA3_Q6K_MMQ=1` (`Q6_K -> MMQ` @ `ne11 >= 512`) | `3,266.7 -> 3,184.5 t/s` (**`-82.2 t/s`**) | `rocBLAS` FP16 Tensor Core GEMM beats `Q6_K` MMQ on `gfx1100`; reverted |
| `Q5_K -> rocBLAS` (`ne11 > 128`) | `3,267.4 -> 3,237.1 t/s` (**`-30.3 t/s`**) | `Q5_K` MMQ (`occupancy=4`) beats `dequant + rocBLAS`; reverted |
| `mmq-config-rdna3.cuh`: `Q5_K` `J=128` `(256, 1, 128, 128)` | `2,798.31 t/s` (**`-469 t/s`**, `tg64` `81.84`) | Higher VGPR/LDS pressure reduced occupancy; reverted |
| `mmq-config-rdna3.cuh`: MoE `J=16` `I=128, nthreads=256` (`IQ3_S`/`IQ3_XXS`/`IQ2_S`) + `Q4_K` `occ=2` | `2,825.19 t/s` (**`-442 t/s`**, `tg64` `81.87`) | Halved `M`-tile parallelism across 256 MoE experts; reverted |
| AMDHSA metadata spill hypothesis (`Q8_0`/`Q5_K`/`IQ3_*`/`Q4_K`) | `scratch = 0` on all 6 hot kernels | No VGPR spills existed (`vgpr=88..246`) |
| `GGML_RDNA3_MMVF_MAX_BS=64` / `128` | `tg64` `86.32 -> 84.95 t/s` / neutral | `mul_mat_vec_f` (`5.0%` prefill) already optimal at default; reverted |
| `GGML_RDNA3_TRANSP_MMVF=0` (`rocBLAS` for `ne01==1` F32) | `3,265.65 t/s` (neutral) | Launch/sync overhead offsets GEMM gain; reverted |
| `op_repeat` (`19.13 ms` in `pp512` trace) | `0.043 ms` steady-state | False positive — one-time cold HIP init launch only |
| Target KV `q4_0/q4_0` under MTP | `109.4 -> 106.1 t/s`, accept `0.645 -> 0.568` | Diverges greedy & hurts MTP acceptance; kept `q5_0/q4_0` default |
| `pp512` cold benchmarking (`power_dpm_force_performance_level=auto`) | `1,928–3,048 t/s` (`±554 t/s` jitter) | Idle `SCLK=115 MHz` ramp; always use warm `pp2048 -r 5` (`±0.6%`) |
