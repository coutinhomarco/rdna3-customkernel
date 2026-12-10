# Custom RDNA3 (`gfx1100`) Kernels & Speculative Serving for `llama.cpp`

**Up to 4.45×–7.01× decode speedup and 3.90× prefill speedup on a single AMD Radeon RX 7900 XT (20 GB GDDR6, Linux ROCm/HIP 7.x)** via custom RDNA3 HIP/WMMA kernels, end-to-end operator fusion, direct HSA AQL `OwnDispatch`, quantized KV-cache/K-Pool engineering, on-policy `DFlash2 v5` / `MTP` speculative decoding, `GSQ-RCO IQ3_S` `256K` + Vision support, and a merged `upstream/master` (`758aae5ae` → `3878a89d5`) runtime.

![Complete RX 7900 XT Journey from Stock ROCm/HIP through Wave 25](docs/full_journey_from_stock_hip.png)

> **What's New in Wave 26 (`3878a89d5`, [#94](https://github.com/coutinhomarco/rdna3-customkernel/issues/94) + [#95](https://github.com/coutinhomarco/rdna3-customkernel/issues/95)):**
> - **Direct HSA AQL `OwnDispatch` + `GGML_RDNA3_KACQ()` (`#95`, `3878a89d5`):** Replays captured kernel-only HIP graph chunks directly on the stream's HSA queue, replacing CP packet acquires with in-kernel `GGML_RDNA3_KACQ()` (`3.57%` keeps acquire at `63K` across `257` chunks, `0-ULP` bit-exact `sha256` parity at `8K` & `63K`), cutting `REAL-12` step latency to **`11.76 ms/step` (`238.68 t/s`, `pt_br` `11.40 ms`)** and `120K` to **`279.08 t/s` (`12.13 ms/step`)** with `0` GTT spill (`86.1–94.1 MiB`).
> - **RDNA3 Prefill WMMA Stack (`#94`, `7bba9fc0d`):** Added `BT=64` chunked BF16 WMMA GDN (`GGML_RDNA3_GDN_CHUNKED_BF16=1`), dense-only `MMB` (`Q4_K`/`Q5_K`/`IQ4_XS` enabled; `Q8_0`/`Q6_K`/`BF16W` `0` since `rocBLAS` wins on `gfx1100`), and FA anti-spill `q_lds` (`3,093–3,120 t/s` @ 63K, `2,935–2,940 t/s` @ 120K).
> - **Wave 25 Foundation (`1c6df2aff`):** On-policy `DFlash2 v5` + `LUT v5` + `AK T=1.2` + 196-commit `upstream/master` merge (`-530 MiB` VRAM).

---

## Headline Results (Single RX 7900 XT, 20 GB VRAM)

| Model & Stack | Workload / Context | Stock / Baseline | Wave 20–25 Optimized | Speedup / Delta | VRAM / GTT |
|---|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B-GSQ-RCO`** + `v5-gsq` (`Wave 26`) | `63.3K` / `120K` (`W26_item1_2`) | `56.2` / `41.3 t/s` *(W6)* | **`273.6` / `279.1 t/s`** (`3,093` / `2,939 pp`) | `12.93` / **`12.13 ms/step`** | `17,444`–`18,046 MiB` / `86.1 MiB` |
| **`Qwen4-35B-A3B-GSQ-RCO`** + `v5-gsq` (`Wave 26`) | `REAL-12` Held-Out (`W26_item1_2`) | `207.73 t/s` *(Base v2)* | **`238.68 t/s`** (**`11.76 ms/step`**, `AL 2.83`) | **`-0.30 ms/step`** vs off | `17,344 MiB` / `94.1 MiB` |
| **`Qwen4-35B-A3B-GSQ-RCO`** + `v5-gsq` (`Wave 25`) | `120K` Core Avg (`ctx=128K`) | `41.29 t/s` *(Wave 6)* | **`289.55 t/s`** (`2,866–2,876 pp`) | **`7.01×`** (`+12.5%` vs Base v2) | **`17,828.8 MiB`** / `70.1 MiB` |
| **`Qwen4-35B-A3B-GSQ-RCO`** + `v5-gsq` (`Wave 25`) | `63.3K` Core Avg (`ctx=64K`) | `56.22 t/s` *(Wave 6)* | **`275.81 t/s`** (`3,033–3,045 pp`) | **`4.91×`** (`+7.8%` vs Base v2) | **`17,212.0 MiB`** / `70.1 MiB` |
| **`Qwen4-35B-A3B-GSQ-RCO`** + `v5-gsq` (`Wave 25`) | `Agent-12` Replay (`12` sessions) | `237.46 t/s` *(Base v2)* | **`267.96 t/s`** (`AL 3.247`) | **`+12.8%`** (`+30.8%` vs W18) | `17,396.2 MiB` / `0` spill |
| **`Qwen4-35B-A3B-GSQ-RCO`** + `v5-gsq` (`Wave 25`) | `REAL-12` Held-Out (`OMP/Code/Reason/PT-BR`) | `207.73 t/s` *(Base v2)* | **`243.79 t/s`** (`AL 2.959`) | **`+17.4%`** (`pt_br +16.4%`) | **`17,073.3 MiB`** / `70.1 MiB` |
| **`Qwen4-35B-A3B-GSQ-RCO`** (`Wave 24`) | `128K -np 2` + GPU Vision | — | **`259.64`** / `2,871.63 pp` | `11.95 ms/step`, `AL 3.28` | **`18,721.0 MiB`** VRAM |
| **`Qwen4-35B-A3B-GSQ-RCO`** (`Wave 24`) | **`256K` + GPU Vision (`-c 262144`)** | — | **`283.17`** / `2,866.84 pp` | `11.92 ms/step`, `AL 3.68` | **`19,987.4 MiB`** (`0` spill) |
| **`Qwen4-35B-A3B-UD-IQ3_S`** + `v4` (`Wave 20`) | `0K` Core Avg (`ctx=64K`) | `65.97 t/s` *(Stock HIP)* | **`293.39 t/s`** (`344.7` Reason) | **`4.45×`** (`5.23×` Reason) | `19,690 MiB` / `0` spill |
| **`Qwen4-35B-A3B-UD-IQ3_S`** + `v4` (`Wave 20`) | `63.3K` Core / Prefill (`ctx=64K`) | `56.22` / `799.45` *(W6)* | **`279.34`** / **`3,120.42 pp`** | **`4.97×`** / **`3.90×`** | `19,448–19,700 MiB` / `0` spill |
| **`Inkling-2-Mini` (`Qwen3.8-27B`)** + TAP v2 | Coding / Tool / Reason | `137.48 t/s` *(W15)* | **`196.58` / `223.42` / `242.06 t/s`** | **`+43.0%`–`+76.1%`** (`255.5` K4) | `0` GTT spill |

> **Full progression:** See [docs/OPTIMIZATION_HISTORY.md](docs/OPTIMIZATION_HISTORY.md) and [outputs/INDEX.md](outputs/INDEX.md) for Waves 1–26 (`Patches 0001–0015`, Wave 24 `0001`, Wave 25 `1c6df2aff`, and Wave 26 `3878a89d5`).

---

## Flagship Progression (`Waves 1 → 26`)

1. **Waves 1–13 (Foundations & HIP Kernels):** Eliminated GTT spill (`20 GB` VRAM cap), quantized Qwen4 KV cache (`K=q5_0 / V=q4_0`), enabled `MMQ + WMMA`, custom RDNA3 `MMVQ` / `Q8_1` / `FlashAttn` / `GDN` / `QSA` kernels, taking `0K` decode from `65.97 t/s` → `188.6 t/s`.
2. **Waves 14–17 (Operator Fusion & K-Pool):** Fused `RMSNorm + Q8_1`, `SwiGLU + Q8_1`, `shared_expert + residual`, `Conv1D + SiLU + Q8_1`, and added `QSA` `K`-Pool / `MMVQ` `B=4` wide kernels (`0K`: `239.0 t/s`; `27B` `TAP v2`: `196.6–255.5 t/s`).
3. **Waves 18–19 (`0K → 120K` Flattening & On-Policy `DFlash2`):** Flattened step latency across `0K → 120K` (`11.85 → 12.47 ms/step`), then ran on-policy `DFlash2` post-training (`Q6_K-v3` + `WiSE-FT` + `ngram-mod` chaining), boosting `120K` to `234.8 t/s` and unseen agent replay to `221.15 t/s`.
4. **Wave 20 (Kernel Squeeze & Adaptive-K):** Squeezed per-step latency to `11.617 ms/step` (`293.39 t/s` `0K` core avg, `344.70 t/s` reasoning, `279.34 t/s` `63.3K`, `272.33 t/s` `120K`, `244.53 t/s` agent replay) with `Adaptive-K ∈ {2..5}` and `VocabTrim=98304` LUT.
5. **Waves 21–24 (`GSQ-RCO IQ3_S` + `256K` + Vision + Custom `IQ1_M`/`IQ2_S`/`IQ2_XS`/`IQ3_S` Kernels):** Added custom RDNA3 dequant/MMVQ kernels (`0` `buffer_gl0_inv`, `0B` register spill), fixed `4D2` `hc_up_pre_q8_0` fusion (`600/600`), and unlocked **`283.17 t/s` at `256K + Vision` in `19,987.4 MiB` VRAM**.
6. **Wave 25 (`DFlash2 v5` On-Policy + Upstream Merge `1c6df2aff`):** Trained `DFlash2 v5` (`Q6_K-v5-gsq`) + `vocab_remap_98304_v5.bin` (`31.6×` lower PT-BR OOV) for `GSQ-RCO IQ3_S` and merged `196` `upstream/master` commits (`-530 MiB` VRAM, `+2.5–3.0%` prefill, **`289.55 t/s` @ 120K**, **`243.79 t/s` @ REAL-12**). See [outputs/wave25-dflash2-v5-upstream-merge/README.md](outputs/wave25-dflash2-v5-upstream-merge/README.md).
7. **Wave 26 (`#94` Prefill WMMA Stack + `#95` Direct HSA AQL `OwnDispatch`, `3878a89d5`):** Added `BT=64` chunked BF16 WMMA GDN, dense `MMB` (`Q4_K`/`Q5_K`/`IQ4_XS` only; `rocBLAS` kept on `Q8_0`/`Q6_K`/`BF16`), FA anti-spill `q_lds`, and direct HSA AQL `OwnDispatch` + `GGML_RDNA3_KACQ()` (`3.57%` keeps acquire at `63K`, `0-ULP` parity at `8K`/`63K`, **`11.76 ms/step` / `238.68 t/s`** `REAL-12`, **`279.08 t/s`** `120K`). See [outputs/wave26-prefill-wmma-own-dispatch/README.md](outputs/wave26-prefill-wmma-own-dispatch/README.md).

---

## Four Engineering Pillars

1. **RDNA3 (`gfx1100`) Kernel & Fusion Engineering**
   Custom Wave32 HIP/inline-assembly kernels (`0` `buffer_gl0_inv`, `0B` spill) and `ggml` graph fusions (`RMSNorm+Q8_1`, `SwiGLU+Q8_1`, `hc_up_pre_q8_0`, `DFlash2` bilinear `candidate_selector`, `GDN` NT-load 8-lane replay) cut dispatch count and VRAM traffic.
2. **VRAM / Bandwidth & Quantization Engineering (`< 20 GB` Ceiling)**
   Dual-slot `128K` + Vision and single-slot `256K` + Vision fit cleanly inside `20,464 MiB` (`17,073`–`19,987 MiB` VRAM, `0` GTT spill) via `GSQ-RCO IQ3_S`, `K=q5_0 / V=q4_0` KV cache, `QSA` K-Pool, and upstream `ggml-alloc` view reuse (`-530 MiB`).
3. **On-Policy Speculative Decoding (`DFlash2 v5`, `Adaptive-K`, `VocabTrim LUT v5`)**
   Confidence-gated `Adaptive-K ∈ {2..5}` (`T=1.2`) keeps verify steps near the `B=4` RDNA3 ridge (`~11.9 ms/step`) while `DFlash2 v5` + `LUT v5` raises real-world acceptance across tool calls, long context, and PT-BR.
4. **Reproducible Benchmarks & Self-Contained Tooling**
   Every wave ships raw JSON/CSV telemetry, parity checks, `ISA`/`VGPR` spill audits, and deterministic plot scripts (`outputs/wave25-dflash2-v5-upstream-merge/tools/plot_full_journey.py`).

---

## Key RDNA3 (`gfx1100`) Engineering Findings

See [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md) for the full deep dive:
- **Never trip `buffer_gl0_inv` or VGPR spilling:** Scalarization + bounded register pressure (`IQ1_M` `107`, `IQ2_S`/`IQ2_XS` `128`, `IQ3_S` `168` VGPRs, `0B` spill) is mandatory on Wave32 `gfx1100`.
- **Wave 20A NT-load GDN beats upstream GDN prologue on `gfx1100`:** Wave 25 A/B confirmed `GGML_RDNA3_UPSTREAM_GDN_FUSE=0` (`11.94–12.03 ms/step`, `239.9–243.8 t/s` REAL-12) beats upstream's GDN prologue (`12.24 ms/step`, `233.4 t/s`), while upstream's `kv_rows` path remains NVIDIA-only (`fattn.cu:775`).
- **`GSQ-RCO IQ3_S` > `UD-IQ3_S` at `120K–256K`:** Saves `~2.19 GiB` VRAM, hits `+10.3%`–`+12.5%` higher decode throughput at `120K` (`289.55 t/s` with `v5-gsq`), and fits `256K + GPU Vision` inside `20 GB`.
- **`hc_up_pre_q8_0` (`4D2`) Fusion Guard:** Quantizing the `MoE` `hc_up` projection input once inside the fused kernel eliminates `600/600` redundant `Q8_1` passes per verify step.

---

## Quick Start

Full serving flags, environment variables, and model recipes are documented in [docs/SERVING_GUIDE.md](docs/SERVING_GUIDE.md) and [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md).

### Option A: `Qwen4-35B-A3B` (`GSQ-RCO IQ3_S` + `DFlash2 v5` + Vision)

```bash
# 1. Build pre-integrated fork (coutinhomarco/llama.cpp-rdna3, rdna3-opt @ 3878a89d5)
git clone https://github.com/coutinhomarco/rdna3-customkernel.git
cd rdna3-customkernel
scripts/build-qwen4.sh

# 2. Launch GSQ-RCO IQ3_S + DFlash2-Q6_K-v5-gsq + LUT v5 (64K / 128K / 256K + Vision)
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf \
scripts/run-qwen4.sh --128k --ngram --probabilistic
```

### Option B: `Qwen3.8-27B` (`Inkling-2-Mini` `IQ4_XS` + `DFlash2` TAP v2)

```bash
./scripts/run-server.sh
```

> **Fork & Patch Series:** Use [`coutinhomarco/llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt` @ `3878a89d5`) directly, or inspect the historical `patches/` series and per-wave directories in [outputs/INDEX.md](outputs/INDEX.md).

---

## Verification Contract

Every wave in this repository follows strict verification gates:
- **Greedy / Parity Match:** Deterministic `seed=42`, `temp=0` parity against baseline (`p512` `PARITY_OK` on Wave 24 custom IQ kernels; coherent multi-domain text sanity in Wave 25 `M0..M2`).
- **ISA & Register Audit:** `llvm-objdump` / HSACO checks confirming `0` `buffer_gl0_inv` and `0B` scratch spill.
- **Fusion Audit:** `GGML_RDNA3_MMVQ_AUDIT` / graph trace verification (`4D2_hc_up_pre_q8_0 = 600/600`).
- **VRAM Hygiene:** `rocm-smi` / `amdgpu` VRAM & GTT delta tracking (`0 MiB` GTT spill; `70.1 MiB` GTT in Wave 25).

---

## Repository Map

| Path | Contents |
|---|---|
| [README.md](README.md) | Overview, headline Wave 1–25 results, quick start |
| [docs/OPTIMIZATION_HISTORY.md](docs/OPTIMIZATION_HISTORY.md) | Full timeline across Waves 1–25 |
| [docs/SERVING_GUIDE.md](docs/SERVING_GUIDE.md) | Production `llama-server` profiles (`GSQ-RCO`, `v5-gsq`, `256K+Vision`, `27B`) |
| [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md) | Hardware-level `gfx1100` kernel, fusion, and memory findings |
| [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md) | Reference for all `GGML_RDNA3_*` runtime & fusion flags |
| [scripts/build-qwen4.sh](scripts/build-qwen4.sh) | Clones & builds `coutinhomarco/llama.cpp-rdna3` (`rdna3-opt`) for `gfx1100` |
| [scripts/run-qwen4.sh](scripts/run-qwen4.sh) | Production launcher for `Qwen4-35B-A3B` (`v5-gsq` + `LUT v5` + `AK T=1.2`) |
| [scripts/run-server.sh](scripts/run-server.sh) | Server launcher (`Qwen3.8-27B` / `Inkling-2-Mini` & general models) |
| [outputs/INDEX.md](outputs/INDEX.md) | Master index of all wave reports, raw JSONs, and tools |
| [outputs/wave26-prefill-wmma-own-dispatch/README.md](outputs/wave26-prefill-wmma-own-dispatch/README.md) | **Wave 26 report (`#94` Prefill WMMA Stack + `#95` Direct HSA AQL `OwnDispatch`)** |
| [outputs/wave25-dflash2-v5-upstream-merge/README.md](outputs/wave25-dflash2-v5-upstream-merge/README.md) | Wave 25 report (`DFlash2 v5` on-policy + upstream `758aae5ae` merge) |
| [outputs/wave21-24-gsq-rco-iq3s/README.md](outputs/wave21-24-gsq-rco-iq3s/README.md) | Waves 21–24 report (`GSQ-RCO IQ3_S`, custom IQ kernels, `256K + Vision`) |

---

## Scope, Limitations & License

- **Target Hardware:** Validated on AMD Radeon RX 7900 XT (`gfx1100`, 20 GB GDDR6, Linux ROCm/HIP 7.x). Other `gfx1100`/`gfx1101`/`gfx1102` cards behave similarly within their VRAM budget; `gfx103x` (RDNA2) and `gfx120x` (RDNA4) are untested.
- **Workloads:** Speculative acceptance lengths (`AL`) depend on domain entropy; code, reasoning, tool-call, and multi-turn agent traces see the highest gains (`AL 2.8–4.0`).
- **License:** Repository scripts, patches, and analysis are released under the **MIT License** (aligned with `llama.cpp`).
