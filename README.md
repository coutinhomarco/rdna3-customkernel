# rdna3-customkernel

**Faster LLM inference on AMD RDNA3 (`gfx1100`) — custom HIP kernels for llama.cpp, tuned and measured on a Radeon RX 7900 XT (20 GB).**

This repository is an open lab notebook: patches against upstream [llama.cpp](https://github.com/ggml-org/llama.cpp),
every benchmark's raw data, GPU profiles, failed experiments, and the reasoning behind each kernel. If you own a
7900-series card and want to run a ~27 B model with speculative decoding at 64K–128K context, or you just want to
learn what actually moves the needle on RDNA3, start here.

> **Status:** research code, one model family, one GPU model. The headline build is reproducible and bit-exact in
> strict mode, but it is *not* a general-purpose llama.cpp fork. See [Scope & limitations](#scope--limitations).

## Results at a glance

Workload: `Qwen3.8-27B UD-IQ4_XS` + `DFlash2 Q4_K_M` draft (speculative decoding, `n_max = 4`), KV cache `K=q5_0 / V=q4_0`,
greedy decoding, HIP Graphs, RX 7900 XT, ROCm 7.2.4. Baseline = **untouched** upstream llama.cpp `e6d624b9a`.

**128K context (123,324-token prompt, `-ub 256`, 18.7 GiB peak VRAM)**

| Metric | Stock Vulkan | Stock HIP | **This repo (Wave 8B)** | vs Vulkan | vs HIP |
|---|---:|---:|---:|---:|---:|
| Cold prefill (tok/s) | 329 | 429 | **≈ 620** | 1.9× | 1.4× |
| Decode, coding (tok/s) | 44.4 | 33.8 | **77.2** | 1.7× | 2.3× |
| Decode, exact copy (tok/s) | 57.6 | 50.2 | **108.4** | 1.9× | 2.2× |

**Smaller windows (same hardware, same stack)** — decode tok/s, strict-exact build

| Context | Coding | Exact copy |
|---|---:|---:|
| 10K | 96.3 | 131.5 |
| 64K | 82.9 | 94.3 |
| 128K | 77.2 | 108.4 |

Outputs are **bit-identical** to the unpatched kernels in strict mode (identical SHA-256 of 384 greedy tokens at
10K / 64K / 128K across coding and copy workloads; 128/128 tokens with `max|Δlogprob| = 0`).
Full tables, methodology and raw JSON: [Optimization history](docs/OPTIMIZATION_HISTORY.md) · [Before the waves](docs/EARLY_EXPERIMENTS.md) ·
[Benchmarking](docs/BENCHMARKING.md) · [Wave 6 stock-vs-patched](outputs/wave6-matvec/README.md#cumulative-gain-from-pure-stock-upstream-llamacpp-e6d624b9a-zero-custom-kernels) ·
[Wave 8B](outputs/wave8b-fusions/README.md) ·
[Qwen3.6-35B-A3B MoE port](outputs/qwen36-35b-a3b-moe/README.md) (222 coding / 294 copy tok/s @ 64K).

## What's in the box

- **One patch** that applies to upstream llama.cpp `e6d624b9a`: [`patches/rdna3-gfx1100-waves1-9-over-upstream-e6d624b9a.patch`](patches/rdna3-gfx1100-waves1-9-over-upstream-e6d624b9a.patch)
  (43 files, ≈ 7.5 k lines: ~20 fusion/MatVec/attention kernels, all behind opt-in `GGML_RDNA3_*` env flags).
- **Build, launch and benchmark scripts** in [`scripts/`](scripts/).
- **Documentation** in [`docs/`](docs/) — architecture, flag reference, optimization history, RDNA3 lessons, benchmarking
  methodology, troubleshooting.
- **~45 experiments** with raw data in [`outputs/`](outputs/INDEX.md): the pre-wave Vulkan→HIP groundwork and its rejected
  ideas ([`docs/EARLY_EXPERIMENTS.md`](docs/EARLY_EXPERIMENTS.md)), the Wave 1–9 kernel work, prefill and decode attention,
  IQ4_XS layouts, adaptive draft width, vLLM comparison, power/clock/undervolt study.

## Quick start

Requirements: AMD RX 7900 XTX/XT (`gfx1100`), Linux, **ROCm/HIP 7.x** (`/opt/rocm`), CMake, git, a C++ toolchain,
`jemalloc` (recommended), and your own GGUF files for the target model and its DFlash2 draft.

```bash
git clone https://github.com/coutinhomarco/rdna3-customkernel && cd rdna3-customkernel

# 1. clone upstream at the pinned commit, apply the patch, build llama-server for gfx1100
scripts/build.sh                     # -> ./llama.cpp-rdna3/build-hip/bin/llama-server

# 2. serve (64K or 128K window; sets every GGML_RDNA3_* flag and the tuned -ub)
MODEL=/path/Qwen3.8-27B-UD-IQ4_XS.gguf \
DRAFT=/path/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
scripts/run-server.sh 128k           # or 64k;  EXACT=1 for strict bit-exact mode

# 3. measure decode speed / acceptance / output hash against the running server
python3 scripts/quick-bench.py
```

The server exposes the normal llama.cpp HTTP API on `127.0.0.1:8080`. All custom kernels are opt-in; run the same
binary without the `GGML_RDNA3_*` variables to get stock behaviour for an A/B comparison. Full flag list:
[docs/ENV_FLAGS.md](docs/ENV_FLAGS.md).

## How it got faster

| Phase | Focus | Effect |
|---|---|---|
| **0 — before the waves** | Stock Vulkan → native HIP: wave32 WMMA decode attention (v1–v3.2), tiled prompt attention, IQ4_XS panel + fused SwiGLU, shared rollback slots, adaptive draft width — and ~12 rejected screens ([details](docs/EARLY_EXPERIMENTS.md)) | 64K coding 59.9 → 80.6 tok/s, 128K 44.8 → 72.7; prefill 64K 448 → 764 tok/s |
| 1–5 | Graph-wide quantized-activation cache and fused Add+RMS / GDN / conv / QK-norm / attention-out kernels | +6–8 % decode |
| 6 | Decode-once Q4_K/Q5_K/Q6_K/IQ3 MatVecs, coalesced `Q8KPanel32`, pipelined IQ4_XS `down_proj` (LM head at 93 % of HBM peak) | +10–13 % decode |
| 7 | Zero-LDS 16-wave long-context decode attention, partial-tile prefill | −29…−37 % attention time, +8 % decode @128K |
| 8A / 8B | IQ3_S LDS grid, SwiGLU fused for 57/64 FFN layers, Wave32 GDN scan, vectorized `dot_v8`, non-temporal KV loads | +2–3 % decode @128K |
| 9 | Kernels for 7/8 columns (DFlash2's native block). Result: **negative** — `n_max = 4` is the optimum on a 7900 XT | documented ridge point |

Kernel-level story (what each does, why, and what failed): [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md) ·
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository map

```
patches/       single upstream-ready patch (Waves 1–9)
scripts/       build.sh · run-server.sh · quick-bench.py
docs/          ARCHITECTURE · ENV_FLAGS · EARLY_EXPERIMENTS · OPTIMIZATION_HISTORY · RDNA3_LESSONS · BENCHMARKING · TROUBLESHOOTING · LEGACY_CHANGELOG
outputs/       one folder per experiment: README, raw JSON/traces, incremental patches, harness scripts  (see outputs/INDEX.md)
CONTRIBUTING.md   how to report results from other cards / send kernels
```

## Scope & limitations

- **Hardware**: developed on one XFX RX 7900 XT (20 GB, 253 W profile, ROCm 7.2.4, CachyOS). `gfx1100` siblings
  (7900 XTX / GRE) should work but are untested; other architectures are not supported.
- **Model**: kernels are shaped for Qwen3.8-27B (hybrid Gated-DeltaNet + attention, IQ4_XS/IQ3/Q4_K/Q5_K mix) with a
  DFlash2 draft. They fall back to stock kernels on other shapes, so other models run — without the speed-up.
- **Upstream**: pinned to llama.cpp `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`; the patch will need rebasing for newer trees.
- **Numerics**: strict mode (`EXACT=1`) is bit-identical to the stock kernels on every tested workload. The default
  fast mode changes FP32 summation order in two kernels (error ≈ 1e-7) and is within noise of strict mode on speed.
- **Scripts in `outputs/`** contain absolute paths from the author's machine; treat them as templates.
- Numbers depend on your prompt, acceptance rate, power profile and silicon; expect ±2 % run-to-run.

## Contributing & results from other cards

Benchmarks from other 7000-series cards, ROCm versions and distros are the most useful contribution — see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements & license

Built on [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT). Draft model approach: DFlash2 block-diffusion
speculative decoding. Repository contents are released under the [MIT License](LICENSE); model weights are not included
and remain under their own licenses.
