# rdna3-customkernel

**High-throughput LLM inference on AMD RDNA3 (`gfx1100`) — custom HIP kernels, speculative execution, and runtime profiling for `llama.cpp`, tuned and validated on a Radeon RX 7900 XT (20 GB).**

This repository is a reproducible engineering lab notebook containing upstream-ready `llama.cpp` patches, raw benchmark suites, HIP Graph-enabled cycle profiles, negative results, and the hardware reasoning behind every kernel. If you run ~27B–30B models with speculative decoding at 64K–128K context on a 7900-series GPU — or want to understand what actually limits RDNA3 inference throughput — start here.

> **Status:** Research-grade patches targeting `gfx1100` on top of upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`e6d624b9a`). All custom kernels are opt-in via `GGML_RDNA3_*` environment variables, and strict mode preserves bit-exact parity with stock kernels. See [Scope & limitations](#scope--limitations).

---

## Executive Summary & Benchmarks

![Complete RX 7900 XT Journey from Literal Stock ROCm/HIP through Wave 17](docs/full_journey_from_stock_hip.png)

All measurements were collected on an **AMD Radeon RX 7900 XT** (20 GB VRAM, 253 W power profile, 84 CUs, Wave32, 756.9 GB/s measured shader read roof) on Linux with **ROCm/HIP 7.x** and **HIP Graphs enabled**.

### 1. Qwen3.8-27B vs. Stock Upstream (`e6d624b9a`) at 128K Context
Workload: `Qwen3.8-27B-UD-IQ4_XS` + `DFlash2-Q4_K_M` (`n_max = 4`), KV cache `K=q5_0 / V=q4_0`, greedy decoding (`temp=0, top_k=1`), `123,324`-token prompt, `-ub 256`, `18.7 GiB` peak VRAM (strict bit-exact Wave 8B):

| Metric | Stock Vulkan | Stock HIP | **Wave 8B (Strict)** | vs. Vulkan | vs. HIP |
|---|---:|---:|---:|---:|---:|
| Cold prefill (`tok/s`) | 329 | 429 | **≈ 620** | 1.9× | 1.4× |
| Decode, coding (`tok/s`) | 44.4 | 33.8 | **77.2** | 1.7× | 2.3× |
| Decode, exact copy (`tok/s`) | 57.6 | 50.2 | **108.4** | 1.9× | 2.2× |

---

### 2. Qwen3.8-27B: Wave 8B → Wave 10 at Actual Cached Context Depths (64K & 128K)
Measured via [`bench_full_suite.py`](outputs/runtime-speculative-optimization/tools/bench_full_suite.py) (`ATTN_V7=7`, `LLAMA_DFLASH_VOCAB_TRIM=98304`, `LLAMA_DFLASH_SKIP_ANCHOR=1`, `--spec-type ngram-mod,draft-dflash`, greedy `temp=0, top_k=1`):
- **64K**: `cache_n = 58,500`, `-ub 512`, `18.21 GiB` peak VRAM
- **128K**: `cache_n = 120,900`, `-ub 256`, `19.32 GiB` peak VRAM

| Metric | Wave 8B (64K) | **Wave 10 (64K)** | 64K Delta | Wave 8B (128K) | **Wave 10 (128K)** | 128K Delta |
|---|---:|---:|---:|---:|---:|---:|
| **Coding (`tok/s`)** | 82.03 | **119.85** | **+46.1%** | 69.17 | **103.70** *(cold 96.92)* | **+49.9%** *(+40.1% cold)* |
| **Reasoning (`tok/s`)** | 48.11 | **49.10** | **+2.1%** | 43.53 | **43.99** | **+1.1%** |
| **Prose (`tok/s`)** | 66.00 | **80.02** *(cold 76.83)* | **+21.2%** | 53.85 | **68.52** *(cold 60.79)* | **+27.2%** |
| **Incremental Prefill (`tok/s`)** | 581.69 | **596.26** | **+2.5%** | 429.30 | **429.72** | +0.1% |
| **Coding Draft Acceptance** | 58.0% | **83.7%** | **+25.7 pp** | 54.7% | **85.6%** | **+30.9 pp** |
| **Peak VRAM (`GiB`)** | 18.21 | **18.21** | 0.00 | 19.32 | **19.32** | 0.00 |
| **Coding Efficiency (`tok/J`)** | 0.413 | **0.564** | **+36.6%** | 0.318 | **0.480** | **+50.9%** |

> **Strict bit-exact mode:** Setting `GGML_RDNA3_ATTN_V7=5` with `VocabTrim=98304`, `AnchorSkip=1`, and `ngram-mod` preserves 100% bit-exact SHA-256 parity with unpatched kernels (`93.54` coding / `142.60` copy on `quick-bench.py`, and `163.38` copy with `ngram-mod`). `ATTN_V7=7` enables Zero-V-Load tile skipping ($2^{-14}$ threshold) for the additional long-context speedup above.

---

### 3. Inkling-2-Mini (`UD-Q3_K_XL`, `inkling2_loop` NVFP4 MoE + `dspark`)
64K-configured speculative decoding (`n_max = 4`, greedy `temp=0, top_k=1`):

| Configuration | Exact Copy (`tok/s`) | Coding (`tok/s`) | Notes |
|---|---:|---:|---|
| **Stock Baseline** | 133.91 | 104.25 | Upstream `441d04598` |
| **Wave 9** | 157.63 *(+17.7%)* | 104.32 | Custom NVFP4 / attention kernels |
| **Wave 9 + `ngram-mod,draft-dflash`** | **185.35** *(+17.6% / +38.4% vs stock)* | **104.00** cold / **186.89** warm | 100% bit-exact (`n-match=8`) |

---

### 4. Qwen4-35B-A3B (`UD-IQ3_S`, 256-Expert MoE + MTP + Vision — Wave 11)
`Qwen4-35B-A3B-UD-IQ3_S` (`27.75 GiB` + `11.3 GiB` host PLE) with MTP (`blk.40`), `K=q5_0 / V=q4_0`, greedy `temp=0`, shared target/draft scratch arena (`LLAMA_SHARE_DRAFT_SCRATCH=1`, `e7c36fa`), and `Q8_0 -> rocBLAS` prefill routing (`5691209`):

| Metric | Baseline | **Wave 11** | Delta |
|---|---:|---:|---:|
| **64K Coding (`llama-cli`, MTP `nmax=2`)** | `103.15 t/s` | **`118.19 t/s`** | **`+14.6%`** |
| **64K Reasoning (`llama-cli`, MTP `nmax=2`)** | `105.82 t/s` | **`116.39 t/s`** | **`+10.0%`** |
| **64K + `--vision-gpu` (`mmproj-Q8_0.gguf`)** | *OOM crash* | **`119.2 t/s` (`982 MiB` free)** | **Enabled** |
| **128K MTP Free VRAM (`-ub 256`, `dub=64`, `q5/q4` draft KV)** | `518 MiB` | **`1,162 MiB`** | **`+644 MiB`** (`~776 MiB` lower peak) |
| **Prefill `pp2048 @ d=0` (`-ub 512`)** | `3,267.37 t/s` | **`3,562.46 t/s`** | **`+9.0%`** |
| **Prefill `pp2048 @ d=0` (`-ub 256`)** | `2,555.13 t/s` | **`3,007.04 t/s`** | **`+17.7%`** |
| **Prefill `pp2048 @ d=0` (`-ub 128`)** | `1,656.17 t/s` | **`2,061.87 t/s`** | **`+24.5%`** |

### 5. Qwen4-35B-A3B + DFlash2-Q6_K (`nmax=3`, `ctx=64K` — Waves 14 → 17 Speculative Latency & Dispatch Reduction)
`Qwen4-35B-A3B-UD-IQ3_S` + `Qwen4-35B-A3B-DFlash2-Q6_K-v2` (`K=3`, `K=q5_0 / V=q4_0`, `-ub 512`, `CHUNK=512`, greedy `temp=0`, **100% 0-ULP bit-exact SHA-256 parity**, **0 eager fallbacks**, **0 mid-gen rebuilds**, **0 B register spill**):

| Metric | Wave 14 Baseline (`806b5fe`) | Wave 15 (`9e2f6a1`) | Wave 16 + Tap/v2 (`eaafcf9`) | **Wave 17 (`71f3b56`, WS-1..WS-4)** | Total Delta (W14 → W17) |
|---|---:|---:|---:|---:|---:|
| **Unprofiled Step Latency (med / P95, `coding`)** | `16.811 / 17.504 ms` | `14.013 / 14.395 ms` *(14.679 post-reboot\*)* | `12.267 / 12.472 ms` | **`11.869 / 12.066 ms`** | **`-4.94 ms` (`-29.4%`)** |
| **Coding (`d=0`, `n_predict=256` / `320`)** | `119.40 t/s` | `143.61 t/s` *(137.48 post-reboot\*)* | `198.45 t/s` (`203.1` @ 320t) | **`203.57 t/s`** (**`209.83 t/s`** @ 320t) | **`+84.2 t/s` (`+70.5%`)** |
| **Core 3-Workload Avg (`d=0` / `63.3K` / `120K`)** | `133.72 / 107.77 / 96.94 t/s` | `163.35 / 141.82 / — t/s` | `244.15 / 183.16 / 166.81 t/s` | **`254.45 / 187.49 / 171.10 t/s`** *(reasoning **`294.9 t/s`** @ `d=0`, **4.47× Stock HIP**)* | **`+90.3% / +74.0% / +76.5%`** |
| **GPU Kernel Launches / Cycle (`roctracer`)** | `2,459` | `2,056` | `1,185` | **`1,058`** (`-127` vs W16; `0` sync ckpt D2H) | **`-1,401` launches (`-57.0%`)** |
| **Mid-Gen Graph Rebuilds (128 steady steps)** | `2` eager | `3` rebuilds / `0` eager | `0` rebuilds / `0` eager | **`0` rebuilds / `0` eager (`128/128` hits)** | **Eliminated** |

*\*Post-power-outage reboot lowered SCLK boost (`3160 → 2880 MHz`, MCLK `1349 MHz`, ~211 W, `+4.75%` step time): same-session `W15_3D_on` ran `14.679 ms / 137.48 t/s` vs `W16+Tap/v2` `12.267 ms / 198.45 t/s` and `Wave 17` `11.869 ms / 203.57 t/s` coding (`254.45 t/s` core avg @ `d=0`, `187.49 t/s` @ `63.3K` with `3,019 t/s` prefill, `171.10 t/s` @ `120K` with `80 MiB` GTT).*

![Wave 14 to Wave 16 + DFlash2 Tap Fix Progression](outputs/wave16-kernel-fusion-dispatch-reduction/wave16_progression_comparison.png)

Full tables and analysis: [Wave 10](outputs/wave10-vskip-vocabtrim/README.md) · [Wave 11 (Qwen4)](outputs/wave11-vram-speculative/README.md) · [Wave 14 (v2.0 Framework)](outputs/wave14-v2-framework/README.md) · [Wave 15 (Spec Latency Reduction)](outputs/wave15-spec-latency-reduction/README.md) · [Wave 16 (Kernel Fusion & Dispatch Reduction)](outputs/wave16-kernel-fusion-dispatch-reduction/README.md) · [**Wave 17 (WS-1..WS-4 Checkpoint & Deep Fusions)**](outputs/wave17-ws1-ws4-fusions/README.md) · [Qwen4-35B-A3B](outputs/qwen4-35b-a3b/README.md) · [Runtime & Speculative Optimization](outputs/runtime-speculative-optimization/README.md) · [Optimization History](docs/OPTIMIZATION_HISTORY.md)

---

## Optimization Progression (Phase 0 – Wave 16)

| Phase | Focus | Key Effect |
|---|---|---|
| **0 — Groundwork** | Vulkan → native HIP: Wave32 WMMA decode attention (`v1–v3.2`), tiled prefill, IQ4_XS panel + fused SwiGLU, shared rollback slots, adaptive draft width ([details](docs/EARLY_EXPERIMENTS.md)) | 64K coding 59.9 → 80.6 tok/s; 128K 44.8 → 72.7; 64K prefill 448 → 764 tok/s |
| **Waves 1–5** | Graph-wide quantized activation cache, direct GDN state access (`−144 MB/step`), fused Add+RMS / GDN / conv / QK-norm / attention-out | +6–8% decode |
| **Wave 6** | Decode-once `Q4_K`/`Q5_K`/`Q6_K`/`IQ3` MatVecs, coalesced `Q8KPanel32`, pipelined IQ4_XS `down_proj` (LM head at 93% of HBM peak) | +10–13% decode |
| **Wave 7** | Zero-LDS 16-wave long-context decode attention, partial-tile prefill | −29…−37% attention time; +8% decode @ 128K |
| **Wave 8A / 8B** | `IQ3_S` LDS grid, fused SwiGLU for 57/64 FFN layers, Wave32 GDN scan, vectorized `dot_v8`, non-temporal KV loads | +2–3% decode @ 128K (strict bit-exact baseline) |
| **Wave 9** | `cols = 7 \| 8` kernels for DFlash2's native block | **Negative** — documented `n_max = 4` ridge point on 7900 XT |
| **Wave 10** | Zero-V-Load tile skipping (`ATTN_V7=6/7`), DFlash2 `VocabTrim=98304` (2.36× faster draft head), Anchor-Column Skip, `ngram-mod,draft-dflash` chaining, PR #33373 replay fix, P0 VOPD compiler audit | **+46.1% @ 64K** / **+49.9% @ 128K** coding; **+16.6%** @ 60K isolated attention |
| **Wave 11** | Shared target/draft scratch arena (`e7c36fa`), `mmproj-Q8_0.gguf` GPU vision, MTP `nmax=2` & `dub=64`, HIP prefill profiling, `Q8_0 -> rocBLAS` (`ne11 > 64`, `5691209`) | **−174…−463 MiB** scratch; Qwen4 **+14.6%** 64K coding (`118.19 t/s`), **+9.0%–24.5%** prefill |
| **Wave 12** | PLE RAM residency (`--lazy-mode off`), `MMVQ_SCALE` (`413ddac`/`293d29f`), `SHGATE` (`15f206f`), Strata `rocBLAS` 44-shape Tensile tuning (`3cf081f`), Strata `QSAROWS` (`4336253`) | **`pp2048` `3,638 t/s` (`+3.74%`)**, `tg64 @ d=0` **+2.96%** (`86.39 t/s`), `tg64 @ 58K` **`+1.63%–1.95%`**, `100%` PLE RAM (`0.14 MiB` disk reads) |
| **Wave 13–14** | DFlash2 `SKIP_ANCHOR` + `VocabTrim=98304`, `MMVQ_B4_WIDE`, 5-op zero-carry HIP `IQ2_S`/`IQ3_S` sign negation, batched `Q6_K`/`Q8_0` MMVQ, opt-in `--ngram` (`+45.5%` edit/copy), modular v2.0 optimizer skill | `d=0` **`133.72 t/s`**, `62.8K` **`107.77 t/s`**, `120K` **`96.94 t/s`**, `pp2048` **`3,758 t/s`**, 9/9 bit-exact SHA-256 |
| **Wave 15** | Unprofiled 7-phase trace (`Phase 0`), 4-slot pinned H2D staging (`29→3`), 2-slot draft `cgraph` cache, 2-stage GPU greedy argmax (`3.97 MB→16 B` D2H), 32-slot LRU graph pool (`0` eager), 8 bit-exact RDNA3 fusions (HC, GDN, QSA FWHT/RoPE, `concat_dim1_vec4`, 2-stage block Top-K, `SWIGLU+Q8_1`) | Step **`16.81 → 14.01 ms`** (`-16.6%`), **`-403` launches/cyc**, coding **`119.40 → 143.61 t/s`** (`+20.3%`), 64K core avg **`163.35 t/s`**, 63K avg **`141.82 t/s`**, 100% bit-exact SHA-256 |
| **Wave 16** | Phases 4A–4F mega-fusions & dispatch reduction (Draft Q8/tail, GDN MMQ-Q8/conv-prep, MoE Q8/ShExp, 80× HC Pre-MLP DPP `Q6_K`, QSA prep + O(N) radix Top-K mask, KV-pad `512` + `OUTPUT` key hash + yield skip) **+ Qwen4 DFlash2 `attn_mix.cur` tap & GGUF v2 (`causal=true`, `layers+1`) fix** | **`-872` launches/cyc** (`2,056→1,184`, `-42.4%`), step **`14.68→12.27 ms`**, `d=0` core avg **`244.15 t/s`** (coding `198.5`, reasoning **`290.0`**, `1.06 tok/J`), **`63.3K` `183.16 t/s`**, **`120K` `166.81 t/s`**, **`0` rebuilds / `0` eager / `0 B` spill** |

---

## Runtime & Speculative Profiling Findings

We profiled production HIP Graph-enabled execution using a custom `LD_PRELOAD` interposer ([`graph_trace.cpp`](outputs/runtime-speculative-optimization/tools/graph_trace.cpp)) to quantify GPU active time vs. host/synchronization gaps, and tested three runtime/MoE hypotheses (full details in [outputs/runtime-speculative-optimization/](outputs/runtime-speculative-optimization/README.md)):

- **Experiment A (HIP Graph-Enabled Cycle Profile)**:
  - **Qwen3.8-27B (Wave 10 Coding)**: **88.6%** GPU active (`3,517.25 ms` across `1,186` graph launches), **11.4%** host/idle gap (`454.4 ms`, Amdahl ceiling **+12.9%**).
  - **Inkling-2-Mini (Wave 9 Coding)**: **85.0%** GPU active (`3,322.35 ms` across `3,001` graph launches), **15.0%** host/idle gap (`588.1 ms`, Amdahl ceiling **+17.6%**).
- **Experiment F (Piecewise HIP Graphs — Rejected / No-Go)**: Total `hipStreamBeginCapture` / `EndCapture` / `Instantiate` / `GraphExecUpdate` overhead is only **0.32%** of wall time on Qwen3.8-27B and **0.57%** on Inkling-2-Mini coding (`1.15%` on copy).
- **Experiment B-lite (`--backend-sampling` — Rejected)**: Cuts `d2h_async` logit transfers by **49%–77%** (`716 → 168 MB` on Qwen3.8-27B, `992 → 506 MB` on Inkling-2-Mini), but GPU-side sampling kernels add **+105–112 ms** of GPU active time, leaving end-to-end throughput flat (`99.89 → 99.51` and `104.32 → 103.22 tok/s`).
- **Experiment E (Inkling-2-Mini MoE Routing Overlap & Grouped NVFP4 v1)**: Measured `22.12 / 40` unique experts per verification step (`1.80×` theoretical weight reuse across 3,400 MoE calls). A dynamic `rpb=2` grouped NVFP4 prototype regressed **~4×** (`103.90 → 26.67 tok/s`) due to VGPR scratch spills from runtime-indexed `tmp[r][m]` arrays and was reverted; future attempts require compile-time specialized `M=2/3/4` bucket kernels.

See [rejected-experiments.md](outputs/runtime-speculative-optimization/rejected-experiments.md) and [external-research-matrix.md](outputs/runtime-speculative-optimization/external-research-matrix.md) for the complete audit.

---

## Quick Start

**Requirements:** AMD RX 7900 XT/XTX (`gfx1100`), Linux, **ROCm/HIP 7.x** (`/opt/rocm`), CMake, Git, C++ toolchain, `jemalloc` (recommended), and GGUF weights for the target model + draft model.

```bash
git clone https://github.com/coutinhomarco/rdna3-customkernel && cd rdna3-customkernel

# 1. Clone upstream llama.cpp (e6d624b9a), apply patch, and build llama-server for gfx1100
#    (scripts/build.sh applies Waves 1-9 by default; apply patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch for Wave 10)
scripts/build.sh                     # -> ./llama.cpp-rdna3/build-hip/bin/llama-server

# 2. Serve (64K or 128K window; sets GGML_RDNA3_* flags and tuned -ub)
MODEL=/path/Qwen3.8-27B-UD-IQ4_XS.gguf \
DRAFT=/path/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
scripts/run-server.sh 128k           # or 64k; EXACT=1 for strict bit-exact mode

# 3. Benchmark decode throughput, draft acceptance, and output SHA-256
python3 scripts/quick-bench.py
```

For **Wave 10** builds, add the Wave 10 runtime flags:
```bash
export GGML_RDNA3_ATTN_V7=7           # use 5 for strict 0-ULP bit-exact parity
export LLAMA_DFLASH_VOCAB_TRIM=98304
export LLAMA_DFLASH_SKIP_ANCHOR=1
# llama-server args:
# --spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 4
```

All custom kernels are opt-in; omit the `GGML_RDNA3_*` variables to run stock `llama.cpp` behavior for A/B testing. Full flag documentation: [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md).

---

## Repository Map

```text
patches/       Consolidated patches over upstream llama.cpp e6d624b9a (Waves 1-9 and Waves 1-10)
scripts/       build.sh · run-server.sh · quick-bench.py
docs/          ARCHITECTURE · ENV_FLAGS · EARLY_EXPERIMENTS · OPTIMIZATION_HISTORY · RDNA3_LESSONS · BENCHMARKING · TROUBLESHOOTING · LEGACY_CHANGELOG
outputs/       Per-experiment READMEs, raw benchmarks, traces, incremental patches, and tools (see outputs/INDEX.md)
  ├── wave10-vskip-vocabtrim/             Wave 10 delta patch and Qwen3.8-27B 64K/128K results
  ├── wave11-vram-speculative/            Wave 11 Qwen4 VRAM/MTP/Vision, HIP prefill profile, and Q8_0->rocBLAS patch
  ├── wave12-qwen4-ple-fusions/           Wave 12–13 PLE residency, populated 57K/120K profiles, MMVQ+SCALE, SHGATE, DFlash2 fusions & launcher
  ├── wave14-v2-framework/                Wave 14 modular v2.0 optimizer framework, fast HIP IQ2/IQ3, batched Q6_K/Q8_0 MMVQ, VocabTrim
  ├── wave15-spec-latency-reduction/      Wave 15 Phases 0–4 speculative latency reduction (16.81→14.01 ms/step, -403 launches/cyc, patches + data)
  ├── wave16-kernel-fusion-dispatch-reduction/  Wave 16 Phases 4A–4F + DFlash2 Tap/v2 fix (2,056→1,184 ops/cyc, 244.2 t/s d=0, 183.2 t/s @ 63K, 166.8 t/s @ 120K)
  ├── runtime-speculative-optimization/   Experiments A/B/E/F, external research matrix, rejected ledger, graph_trace.cpp
  └── inkling2-mini/                      Inkling-2-Mini port and benchmarks
CONTRIBUTING.md   Guidelines for reporting results from other cards or submitting kernels
```

---

## Scope & Limitations

- **Hardware:** Tuned and verified on an XFX RX 7900 XT (20 GB, 253 W profile, ROCm/HIP 7.x, CachyOS). Sibling `gfx1100` cards (7900 XTX / GRE) should work but are untested; other architectures are unsupported.
- **Model Scope:** Kernels target Qwen3.8-27B (hybrid Gated-DeltaNet + attention, `IQ4_XS`/`IQ3`/`Q4_K`/`Q5_K` mix) with DFlash2, Qwen4-35B-A3B (`UD-IQ3_S`, 256-expert MoE + MTP + Vision), and Inkling-2-Mini (`inkling2_loop` NVFP4 MoE). Other tensor shapes automatically fall back to stock kernels.
- **Upstream Base:** Pinned to `llama.cpp` `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`; rebasing is required for newer upstream trees.
- **Numerical Modes:** Strict mode (`EXACT=1` / `ATTN_V7=5`) is bit-identical to stock kernels. Fast mode changes FP32 summation order in two kernels (`~1e-7` delta), and `ATTN_V7=7` skips attention tiles below $2^{-14}$ of the running max.
- **Reproducibility:** Scripts under `outputs/` may reference workstation paths and should be treated as templates. Expect ~±2% run-to-run variance depending on silicon, power limits, and prompt cache state.

---

## Contributing

Benchmarks from other RX 7000-series GPUs, ROCm releases, and Linux distributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements & License

Built on [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT). Speculative drafting uses DFlash2 / DSpark block-diffusion draft models. Repository contents are released under the [MIT License](LICENSE); model weights are not included and remain under their respective licenses.
