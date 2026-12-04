# Strata & PolyStrata Source-Level Research Matrix

| External technique | Existing local equivalent | Previously tested | Transferable | Expected impact | Priority |
|---|---|---|---|---|---|
| **Strata `hipBLASLt` per-shape tuning** (`#6429`, `#6531`) | `cublasGemmEx` (`hipblasGemmEx` default `algo=0`) | `Q8_0 -> rocBLAS` (`5691209`, `+9–24.5%`) | **Yes, via `rocblas_gemm_ex_get_solutions`** (`hipblaslt` not installed on system, `rocblas 5.8` solution API IS exported!) | **`1.48×–1.97×`** on `5/7` hottest Qwen4 GEMMs (`~40+ ms` / `~7–8%` `pp2048`!) | **P0** |
| **Strata `QSAROWS`** (`docs/QSAROWS.md`, `block_scores_rows_kernel`) | `lightning_indexer_kernel_vec` (`N_HEAD=4`, `n_batch < 8`) | No | **Yes** (`N_HEAD=4` fits 4 floats/lane in registers, replaces `q_shared` + 4-pass `__syncthreads` + 20 shuffles with 6 shuffles) | Cuts QSA indexer decode/verify latency (`top_k + indexer` is `~3–5%` @ 57K–120K) | **P1** |
| **Strata Long-Context QSA Scorer** (`2026-10-11-gfx1100-qsa-scores`) | `lightning_indexer_kernel_tile<8, 64, 128, 4>` | No | **Yes** (thread-level independent scoring for `n_batch >= 64` & `n_kv >= 16385`) | `+10–22%` on huge fresh prompts (`131K–240K`); minimal on cached `pp512` (`2.4%` share) | **P2** |
| **Strata `EXPDEC`** (`docs/EXPERTDEC.md`) | `mul_mat_vec_q_moe` + `mmq-few` | Dynamic NVFP4 regressed 4×; Wave 11 MoE reuse `<1.05×` @ `nmax=2` | Low on Qwen4 MTP2 (256 experts, 8 active -> 16 assignments -> `<1.05×` reuse); would matter only with `DFlash2` `T=7` | Low (`<1%` on MTP2) | **P3** |
| **Strata `PLE` Residency** (`#6082`, `--ple-io`) | `--lazy-mode off` (`mmap` `MAP_POPULATE`) | **Done in Wave 12** (`100%` `mincore`, `0.14 MiB` disk read, `19.3 us/tok`) | Already solved | Closed | **Closed** |
| **Strata `PREFILL_HEAD_ALIAS`** | Static `ROCm0` weight buffer (`397.85 MiB`) | No | Low ROI (`128K MTP` already has `1,162 MiB` free; `rocBLAS` needs `<16 MiB` workspace) | Low | **P3** |
| **PolyStrata `Qwen4` + `DFlash2`** (`docs/models/qwen4.md`) | `qwen4exp.cpp` (`t_layer_inp` = `hc_stream_mean`) | Audited in Wave 12 | Needs `DFlash2DraftModel` in `convert_hf_to_gguf.py` | High if DFlash2 beats MTP2 on coding | **P1** |
| **PolyStrata `BasinKV`** (`docs/BASINKV.md`) | Wave 11 Exp M trace sim (`88–90%` hit @ `128–256 MiB`) | Simulated only | Only needed for `256K` or `Q4_K` backbone | Capacity track | **P3** |
