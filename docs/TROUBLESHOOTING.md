# FAQ & troubleshooting

## Which GPUs are supported?

The kernels are written for **`gfx1100`** (Navi 31: RX 7900 XTX / XT / GRE, Radeon PRO W7900/W7800) and are
guarded at runtime by `cc == GGML_CUDA_CC_RDNA3`. They are **developed and benchmarked only on an RX 7900 XT 20 GB**.

| Card | Expectation |
|---|---|
| RX 7900 XTX (24 GB, 96 CU, 960 GB/s) | Should work unchanged; bandwidth-bound kernels should scale with the extra bandwidth; more VRAM allows more headroom at 128K. Not tested — please report numbers. |
| RX 7900 GRE / W7800 | Same ISA; fewer CUs/less bandwidth; the `-ub`, split-K counts and ridge point (`cols`) may shift. Untested. |
| RX 7800 XT / 7700 XT (`gfx1101`/`gfx1102`) | Different compute capability string; the runtime guard may skip the custom paths, or you can try building with `-DGPU_TARGETS=gfx1101`. Untested; VRAM (16 GB / 12 GB) is not enough for this model at long context anyway. |
| RDNA2 / RDNA4 / CDNA | Not supported by these kernels (different register file/ISA tuning). |

Different model? The kernels are specific to Qwen3.8-27B's tensor shapes (hidden 5120, FFN 17408, 48 GDN + 16
attention layers, 24Q/4KV heads, k-quant/IQ mixes) and the DFlash2 verifier shape; many have hard-coded dimensions
and fall back to stock paths when shapes do not match.

## Build problems

| Symptom | Fix |
|---|---|
| `CMAKE_HIP_COMPILER … is not a full path` | `export HIPCXX=/opt/rocm/llvm/bin/clang++ HIP_PATH=/opt/rocm` (set by `scripts/build.sh`) |
| `patch does not apply` | Check out exactly `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. The patch is not guaranteed to apply to newer upstream. |
| `error while loading shared libraries: libhipblas.so.3` | Add ROCm's lib dir to the loader path: `export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH` |
| Long first-run startup | Kernel code objects are loaded lazily; the first prompt after a cold start is slower. |

## Runtime problems

| Symptom | Fix |
|---|---|
| Segfault / `hipErrorInvalidValue` at queue creation | Preload jemalloc (`LD_PRELOAD=/usr/lib/libjemalloc.so.2`). Some ROCm/glibc combos use a 32-byte aligned store that glibc malloc does not guarantee. `run-server.sh` does this automatically. |
| OOM at 128K | Use `-ub 256`, `-np 1`, `-ctk q5_0 -ctv q4_0`, `--cache-ram 0`, close desktop apps using VRAM; `--spec-draft-n-max 7` needs +0.45 GiB. Peak is ≈ 18.7 GiB with `n_max = 4`. |
| Slower with an unusual `--spec-draft-n-max` | The fused kernels cover 4, 5, 7 and 8 target columns (`n_max` 3, 4, 6, 7). Other widths (e.g. `n_max = 5` → 6 columns) silently fall back to stock kernels. Stick to `n_max = 4`. |
| Output differs between stock and patched | Expected with fast mode (`ATTN_V7=5`, `GDN_SCAN=1`); use `EXACT=1` for bit-identical greedy output. If `EXACT=1` also differs, please open an issue with your command line and GPU. |
| Slower than stock | Check that `GGML_RDNA3_*` variables actually reach the process (`strings /proc/<pid>/environ`), that you built with `GPU_TARGETS=gfx1100`, and that HIP Graphs are on (`-DGGML_HIP_GRAPHS=ON`). |

## Is `--spec-draft-n-max 7` (DFlash2's native block) faster?

No, not on a 7900 XT — see [RDNA3_LESSONS.md §2](RDNA3_LESSONS.md#2-the-cols-ridge-point-5-columns-is-the-sweet-spot-wave-9)
and [Wave 9](../outputs/wave9-wide-draft/README.md). It accepts more tokens per cycle (+29 % coding, +55 % copy) but
each cycle takes 56–62 % longer. A GPU with a higher compute-to-bandwidth ratio might behave differently — the
kernels for 7/8 columns are included if you want to test.

## Does this change answer quality?

Exact mode is bit-identical to the unpatched kernels for the tested workloads. Earlier waves also ran the full
answer suites (290 coding cases, 189 held-out, 8 thinking-enabled structured questions) at 64K and 128K with no
regressions ([answer-quality](../outputs/answer-quality/README.md)).

## Why not just use Vulkan?

At the pinned upstream commit, Vulkan was faster than stock HIP for this model at some sizes (see the
[Wave 6 tables](../outputs/wave6-matvec/README.md#cumulative-gain-from-pure-stock-upstream-llamacpp-e6d624b9a-zero-custom-kernels)),
but the custom HIP build is **1.9× (copy) / 1.7× (coding)** faster than stock Vulkan at 128K and 1.9× faster at
cold 128K prefill.

## Can I get the model files here?

No. This repository contains no weights. Use your own `Qwen3.8-27B UD-IQ4_XS` GGUF and a matching `DFlash2` draft GGUF
and respect their licenses.
