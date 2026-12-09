# Custom RDNA3 (`gfx1100`) Kernels & Speculative Serving for `llama.cpp`

**Up to 4.45×–6.81× decode speedup and 3.90× prefill speedup on a single AMD Radeon RX 7900 XT (20 GB GDDR6, Linux ROCm/HIP 7.x)** via custom RDNA3 HIP/WMMA kernels, end-to-end operator fusion, quantized KV-cache/K-Pool engineering, on-policy `DFlash2` / `MTP` speculative decoding, and `GSQ-RCO IQ3_S` large-context + vision support.

![Complete RX 7900 XT Journey from Stock ROCm/HIP through Wave 24](docs/full_journey_from_stock_hip.png)

> **Hero benchmarks:**
> - **`Qwen4-35B-A3B` (`UD-IQ3_S`, Wave 20 + MTP v4, 0K–120K):** `65.97 t/s` stock HIP → **`293.39 t/s`** (`0K` core avg, **`4.45×`**), **`344.70 t/s`** (`0K` reasoning, **`5.23×`**), **`279.34 t/s`** (`63.3K`, **`4.97×`** vs W6), **`272.33 t/s`** (`120K`, **`6.59×`** vs W6), and **`244.53 t/s`** (`12` unseen coding-agent sessions, **`+19.3%`** vs Wave 18).
> - **`Qwen4-35B-A3B-GSQ-RCO` (`IQ3_S` + Vision, Waves 21–24, 64K–256K):** **`262.95 t/s`** (`64K`, `17,270 MiB` VRAM), **`281.36 t/s`** (`120K`, **`6.81×`** vs W6 and **`+10.3%`** vs `UD-IQ3_S` Wave 24), **`259.64 t/s`** (`128K -np 2` + Vision, `18,721 MiB`), and **`283.17 t/s`** (`256K` + Vision, `19,987.4 MiB` VRAM, `0` GTT spill).
> - **`Inkling-2-Mini / Qwen3.8-27B` Dense (`IQ4_XS` + `DFlash2` TAP v2):** `137.48 t/s` → **`196.58 t/s`** coding / **`223.42 t/s`** tool-call / **`242.06 t/s`** reasoning (`255.49 t/s` at `K=4`).

---

## Headline Results (Single RX 7900 XT, 20 GB VRAM)

| Model & Stack | Workload / Context | Stock / Baseline | Wave 20–24 Optimized | Speedup / Delta | VRAM / GTT |
|---|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B-UD-IQ3_S`** + MTP v4 (`Wave 20`) | `0K` Core Avg (`ctx=64K`) | `65.97 t/s` *(Stock HIP)* | **`293.39 t/s`** | **`4.45×`** | `19,690 MiB` / `0` spill |
| **`Qwen4-35B-A3B-UD-IQ3_S`** + MTP v4 (`Wave 20`) | `0K` Reasoning / Coding / Tool | `65.97 t/s` *(Stock HIP)* | **`344.7` / `263.1` / `275.9 t/s`** | **`5.23×`** *(Reason)* | `19,690 MiB` / `0` spill |
| **`Qwen4-35B-A3B-UD-IQ3_S`** + MTP v4 (`Wave 20`) | `63.3K` Core Avg (`ctx=64K`) | `56.22 t/s` *(Wave 6)* | **`279.34 t/s`** | **`4.97×`** | `19,700 MiB` / `0` spill |
| **`Qwen4-35B-A3B-UD-IQ3_S`** + `Q6_K-v3` (`Wave 20`) | `120K` Core Avg (`ctx=128K`) | `41.29 t/s` *(Wave 6)* | **`272.33 t/s`** | **`6.59×`** | `~20.0 GiB` / `76 MiB` GTT |
| **`Qwen4-35B-A3B-UD-IQ3_S`** + `Q6_K-v3` (`Wave 20`) | Held-Out Agent (`12` sessions) | `204.88 t/s` *(Wave 18)* | **`244.53 t/s`** (`AL 3.087`) | **`+19.3%`** | `0` GTT spill |
| **`Qwen4-35B-A3B-GSQ-RCO` (`IQ3_S`)** (`Wave 24`) | `64K` Decode / Prefill | `56.22` / `799.45 t/s` *(W6)* | **`262.95`** / **`3,057.72 t/s`** | **`4.68×` / `3.82×`** | **`17,270.0 MiB`** (`-2.18 GiB` vs UD) |
| **`Qwen4-35B-A3B-GSQ-RCO` (`IQ3_S`)** (`Wave 24`) | `120K` Decode / Prefill | `41.29 t/s` *(W6)* | **`281.36`** / **`2,872.80 t/s`** | **`6.81×`** *(+10.3% vs UD W24)* | **`17,878.8 MiB`** (`-2.19 GiB` vs UD) |
| **`Qwen4-35B-A3B-GSQ-RCO` (`IQ3_S`)** (`Wave 24`) | `128K -np 2` + Vision | — | **`259.64`** / **`2,871.63 t/s`** | `11.95 ms/step`, `AL 3.28` | **`18,721.0 MiB`** VRAM |
| **`Qwen4-35B-A3B-GSQ-RCO` (`IQ3_S`)** (`Wave 24`) | **`256K` + Vision (`-c 262144`)** | — | **`283.17`** / **`2,866.84 t/s`** | `11.92 ms/step`, `AL 3.68` | **`19,987.4 MiB`** (`0` spill) |
| **`Qwen4-35B-A3B-UD-IQ3_S`** (`Wave 24`) | `64K` Prefill (`ctx=64K`) | `799.45 t/s` *(Wave 6)* | **`3,120.42 t/s`** | **`3.90×`** | `19,447.5 MiB` VRAM |
| **`Inkling-2-Mini` (`Qwen3.8-27B`)** + TAP v2 | Coding / Tool / Reason | `137.48 t/s` *(W15)* | **`196.58` / `223.42` / `242.06 t/s`** | **`+43.0%`–`+76.1%`** | `0` GTT spill |

> **Full progression:** See [docs/OPTIMIZATION_HISTORY.md](docs/OPTIMIZATION_HISTORY.md) and [outputs/INDEX.md](outputs/INDEX.md) for Waves 1–24 (`Patches 0001–0015` + Wave 24 `0001`).

---

## Flagship Line (`Waves 1 → 24`)

1. **Waves 1–13 (Foundations & HIP Kernels):** Eliminated GTT spill (`20 GB` VRAM cap), quantized Qwen4 KV cache (`K=q5_0 / V=q4_0`), enabled `MMQ + WMMA`, custom RDNA3 `MMVQ` / `Q8_1` / `FlashAttn` / `GDN` / `QSA` kernels, taking `0K` decode from `65.97 t/s` → `188.6 t/s`.
2. **Waves 14–17 (Operator Fusion & K-Pool):** Fused `RMSNorm + Q8_1`, `SwiGLU + Q8_1`, `shared_expert + residual`, `Conv1D + SiLU + Q8_1`, and added `QSA` `K`-Pool / `MMVQ` `B=4` wide kernels (`0K`: `239.0 t/s`; `27B` `TAP v2`: `196.6–255.5 t/s`).
3. **Waves 18–19 (`0K → 120K` Flattening & On-Policy `DFlash2`):** Flattened step latency across `0K → 120K` (`11.85 → 12.47 ms/step`), then ran single-GPU ROCm on-policy `DFlash2` post-training (`Q6_K-v3` + `WiSE-FT` + `ngram-mod` chaining), boosting `120K` to `234.8 t/s` and unseen agent replay to `221.15 t/s`.
4. **Wave 20 (Kernel Squeeze & Adaptive `K=3`):** Squeezed per-step latency to `11.617 ms/step` (`293.39 t/s` `0K` core avg, `344.70 t/s` reasoning, `279.34 t/s` `63.3K`, `272.33 t/s` `120K`, `244.53 t/s` agent replay) and verified `MTP v4` vs upstream official MTP (`+29` to `+81 t/s`). See [outputs/wave20-kernel-squeeze-adaptive-k/README.md](outputs/wave20-kernel-squeeze-adaptive-k/README.md).
5. **Waves 21–24 (`GSQ-RCO IQ3_S` + `256K` + Vision + Custom `IQ1_M`/`IQ2_S`/`IQ2_XS`/`IQ3_S` Kernels):** Added custom RDNA3 dequant/MMVQ kernels (`0` `buffer_gl0_inv`, `0B` register spill), fixed `4D2` `hc_up_pre_q8_0` fusion (`600/600`), and unlocked **`283.17 t/s` at `256K + Vision` in `19,987.4 MiB` VRAM** (`17,270 MiB` at `64K`). See [outputs/wave21-24-gsq-rco-iq3s/README.md](outputs/wave21-24-gsq-rco-iq3s/README.md).

---

## Four Pillars

1. **RDNA3 (`gfx1100`) Kernel & Fusion Engineering**
   Custom Wave32 HIP/inline-assembly kernels (`0` `buffer_gl0_inv`, `0B` spill) and aggressive `ggml` graph fusions (`RMSNorm+Q8_1`, `SwiGLU+Q8_1`, `hc_up_pre_q8_0`, `DFlash2` bilinear `candidate_selector`, `GDN` fused prep) reduce kernel dispatch count and VRAM traffic.
2. **VRAM / Bandwidth & Quantization Engineering (`< 20 GB` Ceiling)**
   Dual-slot `128K` + Vision and single-slot `256K` + Vision fit cleanly inside `20,464 MiB` (`17,270`–`19,987 MiB` VRAM, `0` GTT spill) via `GSQ-RCO IQ3_S` (`~2.2 GiB` lighter than `UD-IQ3_S`), `K=q5_0 / V=q4_0` KV cache, and `QSA` K-Pool.
3. **Speculative Decoding (`DFlash2`, `MTP v4`, `TAP v2`, `ngram-mod`)**
   Hardware-aligned `K=3` (`B=4` verify batch) on RDNA3 keeps verify latency at `~10.3 ms` (`9.681 ms` GPU `d=0` on `GSQ-RCO`) while raising `AL` to `3.09`–`3.68` across `64K–256K` and real multi-turn agent traces.
4. **Reproducible Benchmarks & Self-Contained Tooling**
   Every wave ships raw JSON/CSV telemetry, parity checks, `ISA`/`VGPR` spill audits, and deterministic plot scripts (`outputs/wave21-24-gsq-rco-iq3s/tools/plot_full_journey.py`).

---

## Key RDNA3 (`gfx1100`) Engineering Findings

See [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md) for the full technical deep dive:
- **Never trip `buffer_gl0_inv` or VGPR spilling:** Scalarization + bounded register pressure (`IQ1_M` `107`, `IQ2_S`/`IQ2_XS` `128`, `IQ3_S` `168` VGPRs, `0B` spill) is mandatory on Wave32 `gfx1100`.
- **Stay on `B=4` (`K=3`):** `B=4` hits the RDNA3 `MMVQ` wide-tile ridge (`9.681 ms` on `GSQ-RCO`); `K=4` (`B=5`) spills into slower `MMQ`/scalar tiles.
- **`GSQ-RCO IQ3_S` > `UD-IQ3_S` at `120K–256K`:** Lower `bpw` saves `~2.18–2.19 GiB` VRAM while delivering `+10.3%` higher decode throughput at `120K` (`281.36` vs `255.15 t/s`) and fitting `256K + Vision` in `19,987.4 MiB`.
- **`hc_up_pre_q8_0` (`4D2`) Fusion Guard:** Quantizing the `MoE` `hc_up` projection input once inside the fused kernel eliminates `600/600` redundant `Q8_1` passes per verify step.

---

## Verification Contract

Every patch and wave in this repository follows strict verification gates:
- **Greedy / Parity Match:** Deterministic `seed=42`, `temp=0` parity against baseline (`p512` `PARITY_OK` on `Wave 24` custom `IQ1_M`/`IQ2_S`/`IQ2_XS`/`IQ3_S` kernels).
- **ISA & Register Audit:** `llvm-objdump` / HSACO checks confirming `0` `buffer_gl0_inv` and `0B` scratch spill.
- **Fusion Audit:** `GGML_RDNA3_MMVQ_AUDIT` / graph trace verification (`4D2_hc_up_pre_q8_0 = 600/600`).
- **VRAM Hygiene:** `rocm-smi` / `amdgpu` VRAM & GTT delta tracking (`0 MiB` GTT spill under `<20 GB` target).

---

## Quick Start

Full serving flags, environment variables, and model recipes are documented in [docs/SERVING_GUIDE.md](docs/SERVING_GUIDE.md) and [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md).

### Option A: `Qwen4-35B-A3B` (`GSQ-RCO IQ3_S` or `UD-IQ3_S` + Vision + `DFlash2` / `MTP`)

```bash
# Default: GSQ-RCO IQ3_S with Vision + 128K/256K support on port 8080
./scripts/run-qwen4.sh

# Dry-run to inspect full llama-server command & RDNA3 env flags
./scripts/run-qwen4.sh --dry-run
```

### Option B: `Qwen3.8-27B` (`Inkling-2-Mini` `IQ4_XS` + `DFlash2` TAP v2)

```bash
./scripts/run-server.sh
```

> **Patch series:** Apply `patches/0001-*.patch` through `0015-*.patch` and `outputs/wave21-24-gsq-rco-iq3s/patches/` on `llama.cpp`, or use the pre-integrated fork `coutinhomarco/llama.cpp-rdna3` (`rdna3-opt` branch).

---

## Repository Map

| Path | Contents |
|---|---|
| [README.md](README.md) | Overview, headline Wave 1–24 results, quick start |
| [docs/OPTIMIZATION_HISTORY.md](docs/OPTIMIZATION_HISTORY.md) | Full timeline across Waves 1–24 (`0001`–`0015` + Wave 24) |
| [docs/SERVING_GUIDE.md](docs/SERVING_GUIDE.md) | Production `llama-server` profiles (`GSQ-RCO 128K/256K+Vision`, `UD-IQ3_S`, `27B`) |
| [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md) | Hardware-level `gfx1100` kernel, fusion, and memory findings |
| [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md) | Reference for all `GGML_RDNA3_*` runtime & fusion flags |
| [scripts/run-qwen4.sh](scripts/run-qwen4.sh) | Production launcher for `Qwen4-35B-A3B` (`GSQ-RCO` / `UD-IQ3_S` + Vision) |
| [scripts/run-server.sh](scripts/run-server.sh) | Server launcher (`Qwen3.8-27B` / `Inkling-2-Mini` & general models) |
| [outputs/INDEX.md](outputs/INDEX.md) | Master index of all wave reports, raw JSONs, and tools |
| [outputs/wave21-24-gsq-rco-iq3s/README.md](outputs/wave21-24-gsq-rco-iq3s/README.md) | Waves 21–24 report (`GSQ-RCO IQ3_S`, custom IQ kernels, `256K + Vision`) |
| [outputs/wave20-kernel-squeeze-adaptive-k/README.md](outputs/wave20-kernel-squeeze-adaptive-k/README.md) | Wave 20 report (`293.4 t/s` `0K`, `344.7 t/s` reason, `MTP v4`) |

---

## Scope, Limitations & License

- **Target Hardware:** Validated on AMD Radeon RX 7900 XT (`gfx1100`, 20 GB GDDR6, Linux ROCm/HIP 7.x). Other `gfx1100`/`gfx1101`/`gfx1102` cards should behave similarly within their VRAM budget; `gfx103x` (RDNA2) and `gfx120x` (RDNA4) are untested.
- **Workloads:** Speculative acceptance lengths (`AL`) depend on domain entropy; code/reasoning/tool-call and multi-turn agent traces see the highest gains (`AL 2.6–3.7`).
- **License:** Repository scripts, patches, and analysis are released under the **MIT License** (aligned with `llama.cpp`).
