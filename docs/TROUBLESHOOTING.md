# FAQ & Troubleshooting

## 1. GPU Support Matrix

All custom kernels target **`gfx1100`** (Navi 31: Radeon RX 7900 XTX / XT / GRE, Radeon PRO W7900 / W7800) and are guarded at runtime by `GGML_CUDA_CC_IS_RDNA3_0(cc)`. Everything in this repo was developed and validated on an **RX 7900 XT (20 GB)**.

| Card | Status & Expectations |
|---|---|
| **RX 7900 XT (20 GB, 84 CU / 42 WGP)** | Primary reference target. All 64K and 128K VRAM budgets are sized for 20 GB. |
| **RX 7900 XTX (24 GB, 96 CU / 48 WGP)** | Same ISA (`gfx1100`); bandwidth-bound kernels scale with extra GDDR6 bandwidth and 24 GB gives +4 GB headroom at 128K. Untested — reports welcome. |
| **RX 7900 GRE / W7800 (`gfx1100`)** | Same ISA, fewer CUs and less bandwidth; optimal `-ub` and speculative `n_max` may shift. Untested. |
| **RX 7800 XT / 7700 XT (`gfx1101`/`gfx1102`)** | Runtime `gfx1100` guard skips custom paths; 12–16 GB VRAM is also too tight for 27B–35B long-context workloads. |
| **RDNA2 / RDNA4 / CDNA** | Unsupported; kernels fall back cleanly to stock `ggml-hip`. |

---

## 2. Build & Common ROCm/HIP Runtime Issues

| Symptom | Cause & Fix |
|---|---|
| `CMAKE_HIP_COMPILER … is not a full path` | Export `HIPCXX=/opt/rocm/llvm/bin/clang++` and `HIP_PATH=/opt/rocm` before running CMake (handled automatically by `scripts/build-qwen4.sh` and `scripts/build.sh`). |
| `patch does not apply` | For **Qwen4 (Waves 1–19)**, don't patch manually — clone [`coutinhomarco/llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3) via `scripts/build-qwen4.sh`. For **Qwen3.8 (Waves 1–10)**, apply `patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch` over commit `e6d624b9a` (via `scripts/build.sh`). |
| `error while loading shared libraries: libhipblas.so.3` | Add ROCm and build libs to `LD_LIBRARY_PATH`: `export LD_LIBRARY_PATH=/path/to/build/bin:/opt/rocm/lib:$LD_LIBRARY_PATH`. |
| Segfault / `hipErrorInvalidValue` at queue creation | Preload jemalloc (`LD_PRELOAD=/usr/lib/libjemalloc.so.2`). Some ROCm + glibc combos issue 32-byte aligned stores that glibc `malloc` does not guarantee. Both `scripts/run-qwen4.sh` and `scripts/run-server.sh` do this automatically. |
| `260+ ms` stutter pauses on first decode steps | Do **not** set `GGML_CUDA_GRAPH_CHUNK_SIZE=0`. ROCclr `hipGraphInstantiate` scales quadratically with graph node count (`~6,900` nodes → `263.6 ms` pauses). Keep `GGML_CUDA_GRAPH_CHUNK_SIZE=512`. |
| Slower than stock / fusions not firing | Verify `GGML_RDNA3_*` vars reached the process (`tr '\0' '\n' < /proc/<pid>/environ \| grep RDNA3`), that you built with `-DGPU_TARGETS=gfx1100 -DGGML_HIP_GRAPHS=ON`, and check fusion hits with `GGML_RDNA3_FUSION_STATS=1`. |
| Mid-run clock drops / preemption spikes | Lock performance level before benchmarking (`rocm-smi --setperflevel high`) and avoid heavy desktop GPU workloads during profiling. |

---

## 3. Qwen4-35B-A3B Specifics (`Waves 11–19`)

| Symptom | Cause & Fix |
|---|---|
| `GGML_ASSERT(m->type == GGML_TYPE_F16)` in `lightning_indexer` / QSA | `GGML_RDNA3_PERSISTENT_KPOOL_META=1` (Wave 18D) emits an `I32 [2,B]` analytic range mask and **requires `GGML_RDNA3_FUSE_INDEXER_TOPK=1`**. Always launch with `scripts/run-qwen4.sh` or set both flags together. |
| Hard AMDGPU reset / terminal crash when increasing `-c` or `-np` | Under `--fit off` + ROCm `NO_VMM=1`, exceeding 20 GiB physical VRAM on an RX 7900 XT (especially with a desktop compositor active) causes an unrecoverable GPU OOM reset. Stay ≤ `19.5 GiB` (`--64k`, `--128k` with `-np 1`, or `--parallel` which caps at `-np 2 --kv-unified -c 131072`). See [SERVING_GUIDE.md](SERVING_GUIDE.md). |
| Poor `DFlash2` draft acceptance (`~35%` instead of `~52%+`) | Ensure **all three** v2/v3 requirements are active: (1) `GGML_RDNA3_DFLASH2_ATTN_MIX_TAP=1` (default `1`), (2) draft GGUF converted with `dflash.attention.causal = true`, and (3) `dflash.target_layers = [20,24,28,32,36]` (post-QSA `i+1` indices). Use [`reconvert_dflash2.py`](../outputs/wave16-kernel-fusion-dispatch-reduction/tools/reconvert_dflash2.py). |
| Lower coding acceptance under `temp=0.6` sampling | Pass `--probabilistic` to `scripts/run-qwen4.sh` (`--spec-draft-sampling probabilistic`). Under non-greedy coding (`temp=0.6`), probabilistic draft sampling materially increases accepted tokens/step while preserving the exact target sampling distribution. |
| Heavy disk I/O or slow token generation on Qwen4 | Pass `--lazy-mode off` so the `11.3 GiB` PLE n-gram tables stay 100% resident in host RAM (`0.14 MiB` disk reads vs paging). Requires ≥ 24–32 GiB host RAM. |
| Slow 63K–120K decode when using `--spec-draft-n-max 4` | On RX 7900 XT, `K=4` (`B=5`) falls out of register-resident `QSAROWS` (`NQ=1..4`) and `mmq_few`, adding `+4.3 ms/step` (`183 → 152 t/s` @ 63K). Always use `--spec-draft-n-max 3`. |
| OOM / GTT spill at `128K` or with `--vision-gpu` | Use `DFlash2-Q6_K` (`320 MiB`) for 64K/128K text (`Q8_0` at `405 MiB` crosses the 20 GiB cliff at 120K), or `DFlash2-Q4_K_M` (`230 MiB`) + `-ub 256` when enabling `--vision-gpu` (`mmproj-Q8_0.gguf`). Always pass `-ctk q5_0 -ctv q4_0 --fit off`. |
| Long `~100 ms` stalls after prompt prefill with `--ctx-checkpoints` | Ensure `GGML_RDNA3_BATCH_COPY=1` (default `1` in Wave 17 WS-1), which replaces 161 sync `CopyDeviceToHost` calls with zero-VRAM chunked `ggml_cuda_batch_copy_kernel`. |
| Higher P95 latency with `GGML_RDNA3_MAPPED_H2D=1` | Expected — direct PCIe shader reads of `70+37 KB` slabs add `+39 µs` med / `+553 µs` P95 unprofiled vs SDMA burst. Keep `GGML_RDNA3_MAPPED_H2D=0` unless you specifically need `-7 MiB` VRAM. |

---

## 4. Qwen3.8-27B Specifics (`Waves 1–10`)

| Symptom | Cause & Fix |
|---|---|
| OOM at 128K on 20 GB | Use `-ub 256 -np 1 -ctk q5_0 -ctv q4_0 --cache-ram 0` and close VRAM-heavy desktop apps. Peak is `18.7–19.3 GiB` with `n_max=4` (`n_max=7` needs `+0.45 GiB`). |
| Why is `--spec-draft-n-max 7` (DFlash2's native block) slower? | On RX 7900 XT, `n_max=7` (`cols=8`) accepts `+29–55%` more tokens/cycle but increases cycle time by `+56–62%` (net loss). Stick to `n_max=4` (`cols=5`); see [Wave 9](../outputs/wave9-wide-draft/README.md). |
| Output differs slightly from stock | Expected with fast mode (`ATTN_V7=7` skips tiles below $2^{-14}$ of running max; `GDN_SCAN=1` changes FP32 reduction order by `~1.8e-7`). Run with `EXACT=1` (`ATTN_V7=5`, `GDN_SCAN=0`) for 0-ULP bit-exact parity. |
| Why HIP instead of Vulkan? | Stock Vulkan beat stock HIP on Qwen3.8-27B at `e6d624b9a`, but the custom HIP build beats stock Vulkan by **1.7× (coding) / 1.9× (copy & 128K prefill)** in strict mode, and even further in Wave 10. |

---

## 5. Inkling-2-Mini Specifics (`Wave 9`)

| Symptom | Cause & Fix |
|---|---|
| Lower coding throughput without n-gram chaining | Pass `--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-match 8` to unlock `185.4 t/s` exact copy and `186.9 t/s` warm coding (100% bit-exact). |
| Severe slowdown with experimental grouped NVFP4 | Dynamic `rpb=2` grouped NVFP4 caused VGPR scratch spills and regressed ~4×; it is reverted and should not be enabled without compile-time `M=2/3/4` specialization. |

---

## 6. General FAQ

- **Does this affect answer quality?** Strict/default modes are 0-ULP bit-identical to stock kernels across all verified workloads. Earlier waves also passed 290 coding cases, 189 held-out prompts, and 8 thinking tasks at 64K and 128K with zero regressions ([answer-quality](../outputs/answer-quality/README.md)).
- **Where are the GGUF model files?** This repository contains patches, tooling, and benchmark data only — no model weights are distributed. Bring your own GGUFs under their respective licenses.
