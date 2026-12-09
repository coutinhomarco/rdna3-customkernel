# rdna3-customkernel

Custom **ROCm/HIP kernels**, **HIP Graph runtime optimizations**, and **speculative decoding** patches for [`llama.cpp`](https://github.com/ggml-org/llama.cpp), engineered and validated for **AMD RDNA3 (`gfx1100`)** on a 20 GB **Radeon RX 7900 XT**.

All optimizations are opt-in via `GGML_RDNA3_*` environment variables, audited for **0 B VGPR register spill**, and validated for **0-ULP greedy bit-exactness** against stock kernels.

---

## Headline Results

![Complete RX 7900 XT Optimization Journey from Stock ROCm/HIP through Wave 19](docs/full_journey_from_stock_hip.png)

Measured on an **AMD Radeon RX 7900 XT** (20 GB GDDR6, 84 CUs / 42 WGPs, Wave32, 756.9 GB/s measured shader read roof) running Linux + **ROCm/HIP 7.x** with **HIP Graphs enabled**, `K=q5_0 / V=q4_0` KV cache, and greedy decoding (`temp=0, top_k=1`).

| Model & Speculative Stack | Context Depth | Stock ROCm/HIP | **Optimized (Latest)** | Speedup | Peak VRAM / GTT | Details |
|---|---:|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (`UD-IQ3_S`) + `DFlash2-Q6_K-v2` (`K=3`) | `0K` (64K ctx) | `66.0 t/s` *(plain)* / `92.6 t/s` *(MTP)* | **`257.4 t/s`** avg · **`300.0 t/s`** reasoning | **3.90×–4.55×** | `19.31 GiB` / `115 MiB` | [Wave 18](outputs/wave18-qsa-long-context/README.md) |
| **Qwen4-35B-A3B** (`UD-IQ3_S`) + `DFlash2-Q6_K-v3` (`K=3`) | `63.3K` (64K ctx) | `56.2 t/s` *(W6)* | **`248.0 t/s`** avg · **`249.0 t/s`** tool · `3,039 t/s` prefill | **4.41×** | `19.39 GiB` / `136 MiB` | [Wave 19](outputs/wave19-dflash2-posttraining/README.md) |
| **Qwen4-35B-A3B** (`UD-IQ3_S`) + `DFlash2-Q6_K-v3` (`K=3`) | `120.0K` (128K ctx) | `41.3 t/s` *(W6)* | **`234.8 t/s`** avg *(peak `242.0`)* · **`251.1 t/s`** tool (+ngram) | **5.69×** | `19.98 GiB` / `136 MiB` | [Wave 19](outputs/wave19-dflash2-posttraining/README.md) |
| **Qwen4-35B-A3B** (`UD-IQ3_S`) + `DFlash2-Q6_K-v3` (`K=3`) | Held-out Agent (12) | `204.9 t/s` *(W18 v2)* | **`221.2 t/s`** avg (`AL 2.57 → 2.74`, `10/12` wins) | **+7.9% over W18** | `19.39 GiB` / `136 MiB` | [Wave 19](outputs/wave19-dflash2-posttraining/README.md) |
| **Qwen4-35B-A3B** (`UD-IQ3_S`) + `DFlash2-v3/v4` (`AK 2..5`) | `0K / 63.3K / 120K` | `66.0 / 56.2 / 41.3` | **`293.4 / 279.3 / 272.3 t/s`** avg · `244.5` agent | **4.44×–6.59×** | `19.69 GiB` / `76 MiB` | [Wave 20](outputs/wave20-kernel-squeeze-adaptive-k/README.md) |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S`) + `DFlash2-v3` (`AK 2..5`) | `64K / 120K / 256K+Vis` | `—` | **`263.0 / 281.4 / 283.2 t/s`** avg · `3,058` prefill | **`+10.3%` vs `UD` @ 120K** | **`17.5 GiB` / `19.5 GiB` @ 256K+Vis** | [Waves 21–24](outputs/wave21-24-gsq-rco-iq3s/README.md) |
| **Qwen3.8-27B** (`UD-IQ4_XS`) + `DFlash2` + `ngram-mod` | `58.5K` (64K ctx) | `57.3 t/s` *(coding)* | **`119.9 t/s`** coding · `0.564 tok/J` | **2.09×** | `18.21 GiB` / `0` spill | [Wave 10](outputs/wave10-vskip-vocabtrim/README.md) |
| **Qwen3.8-27B** (`UD-IQ4_XS`) + `DFlash2` + `ngram-mod` | `120.9K` (128K ctx) | `33.8 t/s` *(coding)* | **`103.7 t/s`** coding · `0.480 tok/J` | **3.07×** | `19.32 GiB` / `0` spill | [Wave 10](outputs/wave10-vskip-vocabtrim/README.md) |
| **Inkling-2-Mini** (`UD-Q3_K_XL` NVFP4 MoE) + `dspark` | `0K` (64K ctx) | `133.9 t/s` *(copy)* | **`185.4 t/s`** copy · **`186.9 t/s`** warm coding | **1.38×** | `—` | [Inkling-2-Mini](outputs/inkling2-mini/README.md) |

---

## Flagship Line: Qwen4-35B-A3B + DFlash2 (`Waves 14 → 24`)

`Qwen4-35B-A3B` is a 40-layer hybrid architecture (**30 Gated-DeltaNet + 10 QSA sparse attention**, 256-expert top-8 MoE, 4-stream Hyper-Connections, host-resident PLE) paired with a 5-layer `DFlash2` block-diffusion drafter (`K=3`, batch `B=4`).

| Milestone | Unprofiled Step (`0K / 63K / 120K`) | Kernel Dispatches / Cycle | `d=0` Core Avg (`coding / reason / tool`) | `63.3K` Core Avg | `120K` Core Avg | Graph Rebuilds |
|---|---:|---:|---:|---:|---:|---:|
| **Wave 14** (`806b5fe`) | `16.81 / — / — ms` | `2,459` | `133.7 t/s` (`119.4` coding) | `107.8 t/s` | `96.9 t/s` | `2` eager |
| **Wave 15** (`9e2f6a1`) | `14.01 / — / — ms` | `2,056` | `163.4 t/s` (`143.6` coding) | `141.8 t/s` | `—` | `3` rebuilds / `0` eager |
| **Wave 16 + Tap/v2** (`eaafcf9`) | `12.27 / — / — ms` | `1,185` | `244.2 t/s` (`198.5 / 290.0 / 244.0`) | `183.2 t/s` | `166.8 t/s` | **`0` rebuilds / `0` eager** |
| **Wave 17** (`71f3b56`) | `11.87 / 15.48 / 16.73 ms` | `1,058` (`-57.0%`) | `254.5 t/s` (`203.6 / 294.9 / 264.9`) | `187.5 t/s` | `171.1 t/s` | **`0` rebuilds / `0` eager** |
| **Wave 18** (`dc278cf`) | `11.85 / 12.26 / 12.47 ms` | `~1,048` | **`257.4 t/s` (`205.5 / 300.0 / 266.8`)** | `245.4 t/s` (`+30.9%`) | `218.1 t/s` (`+27.5%`) | **`0` rebuilds / `0` eager** |
| **Wave 19** (`a590ec4` + `Q6_K-v3`) | **`11.90 / 12.23 / 12.26 ms`** | **`~1,048`** | `216.5` coding / `196.9` pt-br · **`221.2` agent** | **`248.0 t/s`** | **`234.8 t/s` (`+7.7%`, peak `242.0`)** | **`0` rebuilds / `0` eager** |
| **Wave 20** (`c0739d8` + `AK 2..5 + LUT`) | `11.62 ms` *(K=3)* | `~1,020` | **`293.4 t/s`** (`v4`, `344.7` reas) | **`279.3 t/s`** (`v4`) | **`272.3 t/s`** (`v3`, `244.5` agent) | **`0` rebuilds / `0` eager** |
| **Waves 21–24** (`0dd6fc8`, `GSQ-RCO IQ3_S`) | **`11.89 / 11.89 ms`** *(64K/120K)* | `—` | **`9.68 ms`** `tgt` (`B=4 d=0`, `-0.07 ms` vs `UD`) | **`263.0 t/s`** (`17.27 GiB`) | **`281.4 t/s`** (`283.2` @ 256K+Vis) | **`0` spill** |

### Four Pillars Behind the Speedup

1. **Aggressive Kernel Fusion & Dispatch Reduction (`2,459 → 1,058` ops/cycle):**
   Eliminated **1,401 kernel launches per speculative step** across GDN layers (`conv_prep_silu_l2norm`, `norm_sigmoid_mmq_q8`), MoE layers (`256`-WG atomic last-block router+TopK, fused SwiGLU-Q8, deferred `moe_weighted_reduction` folded into `shgate+hc_post+norm`), Hyper-Connections (80× `hc_down_scale_silu_q8_0` + 1024-thread DPP `hc_up_pre_q6_K`, eliminating `20.5 MB/step` of DRAM roundtrips), QSA layers (fused k-pool prep, O(N) HIP-graph-safe radix-select `TOP_K+TOP_K_MASK`, deferred `keep`-fill, fused `K` RoPE+FWHT256+`Q5_0` and `V` FWHT64+`Q4_0`), and the `dflash2` drafter (`conv_k2+add+norm+q8`, post-TopK lattice packer).
2. **Hardware-Native RDNA3 (`gfx1100`) Kernels:**
   Wave32 coalesced loads, hardware DPP `warp_reduce_sum<16>`, graph-wide quantized activation cache (`Q8_1` / `Q8_1_EXACT` / MMQ-WMMA layouts), 5-op zero-carry `IQ2_S`/`IQ3_S` sign negation, and `0 B` VGPR register spill across every custom kernel.
3. **Zero-Stall HIP Graph Runtime & Memory Hygiene:**
   32-slot LRU HIP Graph cache with `CHUNK=512`, `OUTPUT`-node key hashing, and `512`-padded KV buckets (`128/128` steady-state graph hits, `0` eager fallbacks); 2-stage GPU greedy argmax (`3.97 MB → 16 B` D2H); pinned H2D staging + in-graph D2D scatter (`29 → 3` copies); zero-VRAM `16 MiB` chunked `hipHostMallocMapped` checkpoint batching (`322 → 0` sync D2H calls, `-122 ms` per checkpoint); and `--lazy-mode off` physical RAM residency for PLE tables (`80 MiB` GTT at 120K).
4. **Speculative Pipeline Alignment:**
   Fixed Qwen4 `DFlash2` training/inference parity (`attn_mix.cur` tap, `causal=true`, `target_layers=[20,24,28,32,36]`), trimmed the draft LM head (`VocabTrim=98304`), skipped anchor-column projection, and tuned draft width to the RDNA3 `K=3` (`B=4`) long-context ridge point.

---

## Key RDNA3 Engineering Findings

Negative results are documented with the same rigor as wins. Full catalog in [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md).

| Finding | Measured Evidence | Design Rule |
|---|---|---|
| **Atomic last-block beats cooperative grid sync in HIP Graphs** | `WS-4c1` 256-WG atomic last-block (`glc` L2 bypass): **`-291 µs/step`**. `WS-4a` `hipLaunchCooperativeKernel` + `grid.sync()` captured cleanly, but ROCclr GWS/CP drains added **`+12.5 µs`/site × 80 = `+1.004 ms/step`**. | Use atomic last-block for multi-WG → single-WG reductions; avoid `hipLaunchCooperativeKernel` inside unrolled ROCm 7.x HIP Graphs. |
| **ROCclr `hipGraphInstantiate` scales quadratically** | Collapsing a ~6,900-node graph (`CHUNK=0`) saved `39 µs` steady-state but caused `263.6 ms` instantiation pauses (`-22.4 t/s`). | Keep `GGML_CUDA_GRAPH_CHUNK_SIZE=512` for target graphs; collapse only small draft graphs (`≤1024` nodes). |
| **SDMA burst beats direct mapped PCIe shader reads** | `GGML_RDNA3_MAPPED_H2D=1` eliminated steady-state H2D ops (`-7 MiB` VRAM) but reading `70+37 KB` over PCIe regressed unprofiled latency by **`+39 µs` med / `+553 µs` P95**. | Keep `GGML_RDNA3_MAPPED_H2D=0` by default; always gate on **unprofiled** latency, never `roctracer` wall time. |
| **Short-context WMMA beats `fattn-vec` below `2048` KV** | Routing `Q->ne[1] <= 4` to `fattn-vec` at `n_kv <= 2048` saved 20 dequant launches/step but regressed **`+224 µs/step`** vs `fattn-mma-f16`. | Keep `fattn-vec` threshold at `K->ne[1] > 2048` on `gfx1100`. |
| **`K=3` (`B=4`) is the long-context ridge point on 7900 XT** | At `63.3K`, `K=4` (`B=5`) spills out of register-resident `QSAROWS` (`NQ=1..4`) and `mmq_few`, adding **`+4.3 ms/step`** (`183.2 → 151.7 t/s`). | Use `--spec-draft-n-max 3` across 0–128K context. |
| **80 MiB Infinity Cache captures `B=4` MoE expert reuse** | Active MoE weights (~35 MB/layer) fit in Infinity Cache; `mul_mat_vec_q_moe` sustains `590–678 GB/s` (87–99% STREAM), beating padded grouped `MMQ` by `1.86 ms/step`. | Keep `mul_mat_vec_q_moe` for decode `B <= 4`; guard any grouped MoE with compile-time `M` specialization to avoid VGPR spill. |
| **LDS-only barriers stop L0 cache flushing on IQ LUT MMQ** | `__syncthreads()` compiles on `gfx1100` to `s_barrier; buffer_gl0_inv`, wiping the 32 KB L0 cache 4×/K-tile. Replacing with local-only fences (`ggml_cuda_mmq_syncthreads_lds`) emits `0` `buffer_gl0_inv`. | Use LDS-only fences inside `mul_mat_q` tiles so read-only IQ grids and `y` tiles remain hot in L0. |
| **2 KB `iq3s_grid` in L0 beats LDS LUT staging** | Staging `iq3s_grid` in LDS triggers 32-way bank conflicts (`+4.6 ms/chunk` prefill, `+65 µs` decode `hw16`), whereas 2 KB `iq3s_grid` stays 100% resident in the 32 KB L0 vector cache. | Keep IQ grid tables in global/constant L0 cache and use register-only `u[0..7]` reuse (`0 B` spill). |

---

## Verification Contract

Every accepted patch in this repository satisfies four gates before commit:

1. **Unprofiled Ground Truth:** Decisions are gated on unprofiled `step_total_ms` (median & P95) and `tok/s` via a compile-gated 7-phase timer (`SPEC_TIMING_FILE`). `roctracer` inflates inter-kernel gaps (`~1.1 → ~3.3 µs`) and is used strictly for kernel count and relative hotspots.
2. **Zero Register Spill:** Every custom HIP kernel is audited via `llvm-objcopy` + `llvm-readobj --notes` to confirm `private_segment_fixed_size = 0 B`.
3. **Numerical Parity:** Strict / default decode modes preserve **0-ULP bit-exact greedy SHA-256 parity** (`temp=0, top_k=1`) across multi-request checkpoint, restore, and 256–320 token coding runs.
4. **20 GB VRAM Hygiene:** Every long-context configuration (64K and 128K) is verified against `/sys/class/drm/card*/device/mem_info_{vram,gtt}_used` for zero VRAM-to-GTT spill.

---

## Quick Start

**Requirements:** AMD Radeon RX 7900 XT / XTX (`gfx1100`), Linux, **ROCm/HIP 7.x** (`/opt/rocm`), CMake, Git, `jemalloc` (recommended), and GGUF weights for your target + draft models.

### Option A: Qwen4-35B-A3B + DFlash2 (Waves 11–24 — Recommended)

Builds from the pre-patched fork [**`coutinhomarco/llama.cpp-rdna3`**](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt` branch — contains all verified commits from Waves 1–24; incremental patches are also archived in [wave14](outputs/wave14-v2-framework/README.md) → [wave21-24](outputs/wave21-24-gsq-rco-iq3s/README.md)):

```bash
git clone https://github.com/coutinhomarco/rdna3-customkernel.git && cd rdna3-customkernel

# 1. Clone coutinhomarco/llama.cpp-rdna3 (rdna3-opt) and build llama-server for gfx1100
scripts/build-qwen4.sh

# 2. Serve with all Wave 12–19 RDNA3 flags enabled (64K interactive coding with ngram + probabilistic draft):
MODEL=/path/to/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf \
scripts/run-qwen4.sh --64k --ngram --probabilistic
# Other presets: --128k | --parallel (2-slot multi-agent on 20 GB) | --mtp (no draft file) | --greedy

# 3. Verify decode throughput, draft acceptance, and greedy SHA-256 (launch server with --greedy)
python3 scripts/quick-bench.py
```

> **Note on `DFlash2-Q6_K-v2` vs `v3`:** Start with `DFlash2-Q6_K-v2` converted from `RadixArk/Qwen4-35B-A3B-Dflash2` via [`reconvert_dflash2.py`](outputs/wave16-kernel-fusion-dispatch-reduction/tools/reconvert_dflash2.py) (`257 / 245 / 218 t/s`), or reproduce `DFlash2-Q6_K-v3` locally (`248 / 235 t/s`, `+16.3 t/s` on coding agents) using [`outputs/wave19-dflash2-posttraining/`](outputs/wave19-dflash2-posttraining/README.md). No draft file? Pass `--mtp` to use the built-in MTP head. See **[docs/SERVING_GUIDE.md](docs/SERVING_GUIDE.md)** for RX 7900 XT (20 GB) vs XTX (24 GB) sizing and multi-agent serving.

### Option B: Qwen3.8-27B (Waves 1–10 Consolidated Patch)

```bash
# 1. Clone upstream llama.cpp (e6d624b9a), apply Waves 1–10 patch, and build for gfx1100
scripts/build.sh

# 2. Serve (64K or 128K; set EXACT=1 for strict 0-ULP parity)
MODEL=/path/to/Qwen3.8-27B-UD-IQ4_XS.gguf \
DRAFT=/path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
scripts/run-server.sh 128k

# 3. Verify decode throughput, acceptance rate, and greedy SHA-256
python3 scripts/quick-bench.py
```

Omit `GGML_RDNA3_*` flags at any time to fall back to stock `llama.cpp` behavior for A/B validation. See [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md) for the complete flag reference.

---

## Repository Map

```text
rdna3-customkernel/
├── docs/
│   ├── full_journey_from_stock_hip.png   # Complete Stock HIP → Wave 19 benchmark overview
│   ├── SERVING_GUIDE.md                  # Practical setup, RX 7900 XT/XTX sizing & multi-agent serving
│   ├── ARCHITECTURE.md                   # Kernel design & HIP Graph integration
│   ├── OPTIMIZATION_HISTORY.md           # Chronological index of Waves 0–24
│   ├── RDNA3_LESSONS.md                  # Hardware findings, compiler quirks & rejected ideas
│   ├── ENV_FLAGS.md                      # Complete GGML_RDNA3_* environment flag reference
│   ├── BENCHMARKING.md                   # Measurement protocol & hardware setup
│   └── TROUBLESHOOTING.md                # Common ROCm/HIP build and runtime issues
├── patches/                              # Qwen3.8 Waves 1–10 patch (Qwen4 Waves 1–24 live in llama.cpp-rdna3)
├── scripts/                              # build-qwen4.sh · run-qwen4.sh · build.sh · run-server.sh · quick-bench.py
├── skills/                               # Hardware-aware local LLM GPU optimization skill framework
└── outputs/                              # Per-wave patches, raw JSON benchmarks, traces & tools
    ├── INDEX.md                          # Full directory index of all experiments
    ├── wave21-24-gsq-rco-iq3s/           # Waves 21–24: GSQ-RCO IQ3_S kernels, IQ1_M MMQ, LDS-only barriers (281.4/283.2 t/s @ 120K/256K+Vis)
    ├── wave20-kernel-squeeze-adaptive-k/ # Wave 20: GDN replay, BF16 MMVF, Adaptive-K (2..5), VocabTrim LUT, Draft-OPD v4 (293.4/279.3/272.3 t/s)
    ├── wave19-dflash2-posttraining/      # Wave 19 (WS-19A–D): zero-copy ngram-mod + DFlash2-Q6_K-v3 (248.0 / 234.8 t/s, 221.2 agent)
    ├── wave18-qsa-long-context/          # Wave 18 (WS-18C/D/B+A): QSA long-context knee eliminated (257.4 / 245.4 / 218.1 t/s)
    ├── wave17-ws1-ws4-fusions/           # Wave 17 (WS-1..WS-4): 1,058 ops/cyc, 11.87 ms, 254.5 / 187.5 / 171.1 t/s
    ├── wave16-kernel-fusion-dispatch-reduction/  # Wave 16 (4A–4F) + DFlash2 Tap/v2 fix
    ├── wave15-spec-latency-reduction/    # Wave 15 (Phases 0–4): staged H2D, GPU argmax, 32-slot LRU graph pool
    ├── wave14-v2-framework/              # Wave 14: fast HIP IQ2/IQ3, batched Q6_K/Q8_0 MMVQ, VocabTrim
    ├── wave12-qwen4-ple-fusions/         # Waves 12–13: PLE RAM residency, Strata rocBLAS/QSAROWS, launcher
    ├── wave11-vram-speculative/          # Wave 11: shared scratch arena, GPU vision, Q8_0 -> rocBLAS prefill
    ├── wave10-vskip-vocabtrim/           # Wave 10: Zero-V-Load attention, VocabTrim, ngram+DFlash2
    ├── runtime-speculative-optimization/ # HIP Graph interposer profiling & rejected experiments ledger
    └── inkling2-mini/                    # Inkling-2-Mini NVFP4 MoE + dspark port & benchmarks
```

---

## Scope, Limitations & License

- **Hardware Target:** Tuned and verified on an XFX Radeon RX 7900 XT (20 GB, 253 W profile, ROCm/HIP 7.x, Linux). Sibling `gfx1100` GPUs (RX 7900 XTX / GRE) should work directly; other architectures fall back to stock `ggml-hip` kernels.
- **Model Scope:** Specialized kernels target `Qwen4-35B-A3B` (`qwen4exp`), `Qwen3.8-27B`, and `Inkling-2-Mini` (`inkling2_loop`). Unmatched tensor shapes automatically fall back to stock kernels.
- **Reproducibility:** Expect ~±2% run-to-run variance from silicon boost clocks, thermal state, and power caps. Scripts inside `outputs/*/tools/` are archived templates and may need local model/binary path edits.
- **License:** Built on [`llama.cpp` / `ggml`](https://github.com/ggml-org/llama.cpp) (MIT). Repository code, patches, and documentation are released under the [MIT License](LICENSE). Model weights are not included. Contributions and benchmarks from other RDNA3 cards are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
