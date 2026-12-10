# Wave 25 — On-Policy `DFlash2 v5` for `GSQ-RCO IQ3_S` + Upstream `llama.cpp` Merge (`1c6df2aff`)

**Hardware:** AMD Radeon RX 7900 XT (20 GiB GDDR6, `gfx1100`, ROCm/HIP 7.x, Linux)  
**Target Model:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`, `K=q5_0 / V=q4_0`, `-ub 512`)  
**Draft Stack:** `Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf` + `vocab_remap_98304_v5.bin` + `Adaptive-K (2..5, T=1.2)`  
**`llama.cpp` Branch:** [`coutinhomarco/llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3) `rdna3-opt` (commit `1c6df2aff`, merging `upstream/master` `758aae5ae` onto `0dd6fc8a8`)

---

## 1. Part A — On-Policy `DFlash2 v5` for `GSQ-RCO IQ3_S`

`DFlash2 v5` was post-trained on-policy directly against `GSQ-RCO-IQ3_S` rollouts (`18/18` consecutive validation bests; WiSE-FT `alpha=1.00` won with `score5 = 3.9609` across `24,496` held-out validation blocks) alongside a frequency-remapped `VocabTrim=98304` LUT (`vocab_remap_98304_v5.bin`, promoting `8,298` high-frequency IDs `>= 98304` including PT-BR tokens).

### Validation Acceptance (`K=5`, `24,496` blocks)

| Slice | Baseline (`step=0`) `al5` | `v5` (`alpha=1.00`) `al5` | Delta |
|---|---:|---:|---:|
| **All** (`24,496` blocks) | `3.7384` | **`3.9652`** | **`+6.07%`** |
| **Tool Call** (`5,853`) | `3.4051` | **`3.9699`** | **`+16.59%`** |
| **Long Context** (`5,500`) | `3.2340` | **`3.6678`** | **`+13.41%`** |
| **Mid Context** (`4,428`) | `3.3977` | **`3.8218`** | **`+12.48%`** |
| **PT-BR** (`5,249`) | `2.9196` | **`3.1259`** | **`+7.07%`** |
| **Coding** (`7,402`) | `3.8977` | **`4.0415`** | **`+3.69%`** |
| **Reasoning** (`5,992`) | `4.5843` | **`4.6015`** | **`+0.38%`** |

### `VocabTrim=98304` LUT v5 OOV Reduction

| Domain | Raw OOV (`< 98304`) | LUT v5 OOV (`vocab_remap_98304_v5.bin`) | Reduction |
|---|---:|---:|---:|
| **PT-BR** (`69,726` val tokens) | `6.9271%` | **`0.2194%`** | **`31.6×`** |
| **Tool Call** (`50,665`) | `0.0987%` | **`0.0158%`** | **`6.2×`** |
| **Coding** (`138,745`) | `0.1052%` | **`0.0281%`** | **`3.7×`** |
| **Reasoning** (`113,417`) | `0.5378%` | **`0.1957%`** | **`2.7×`** |

### Stage 5 Unprofiled RX 7900 XT A/B (`GSQ-RCO IQ3_S`, pre-merge `0dd6fc8a8`)

| Drafter Stack | `0K` Core (`T=1.5` / `1.2`) | `63.3K` Core | `120K` Core | `Agent-12` Replay | `REAL-12` Held-Out | `REAL-12` PT-BR |
|---|---:|---:|---:|---:|---:|---:|
| **Base v2** (`AK 1.5`) | `290.44 t/s` | `255.75 t/s` | `257.45 t/s` | `237.46 t/s` (`AL 2.768`) | `207.73 t/s` (`AL 2.460`) | `197.01 t/s` |
| **v4 + LUT v4** (`AK 1.5`) | `324.31 t/s` | `251.12 t/s` | `275.92 t/s` | `255.47 t/s` (`AL 2.990`) | `212.38 t/s` (`AL 2.498`) | `205.26 t/s` |
| **`v5-gsq` + LUT v5 (`AK T=1.2`)** | **`305.38`** / `291.51 t/s` | **`273.66 t/s`** (`+7.0%`) | **`289.55 t/s`** (`+12.5%`, `7.01×` vs W6) | **`258.54`** (`267.96` @ `S=0.055`, `+12.8%`) | **`236.89 t/s`** (`+14.0%`) | **`229.27 t/s`** (`+16.4%`) |

* At `0K` with `AK T=1.5`, `v5-gsq + LUT v5` reaches **`411.58 t/s`** on reasoning and **`435.27 t/s`** on `edit_copy`.
* Peak VRAM stays between `17,407` and `18,353 MiB` with `76–92 MiB` GTT (`0` spill).

---

## 2. Part B — Upstream `llama.cpp` Merge (`59b716523..758aae5ae` → `1c6df2aff`)

Merged `196` commits from `upstream/master` (`758aae5ae`) into `rdna3-opt` with zero textual conflicts in our core Wave 20–24 kernels (`mmq*.cu/cuh`, `mmvq.cu`, `mmvf.cu`, `mmq-few.cu`, `common/speculative.cpp`, `fattn*.cu`), bringing:
- `ggml-alloc` view reuse (`866dc60a3`) — **`-524` to `-535 MiB` peak VRAM** across `63K / 120K / REAL-12` and lower GTT (`70.1 MiB`).
- Jinja bitmask media marker ordering (`8b8de44c2`, `56354d960`) replacing our earlier `slot_prefix` workaround in `tools/server/server-common.cpp`.
- Anthropic API prompt caching (`0a59041a3`), `ctx-checkpoint` thinning (`882eca0e0`), HIP DPP `warp_prefix_inclusive_sum` (`8e821c729`), and `mtmd` `no_realloc` (`489b7443e`).

### Surgical Merge Fixes & Env-Gated A/B Switches
1. `tools/server/server-common.cpp`: removed obsolete `slot_prefix` post-processing loop to align cleanly with upstream Jinja media bitmask.
2. `src/models/qwen4exp.cpp`: initialized `inp->n_group = sel_group(...)` before `inp->skip_qsa_score` and fixed `can_reuse` to compute `want_n_group` first.
3. `ggml/src/ggml-cuda/gated_delta_net.cu`: added `!prologue` guard to the RDNA3 8-lane custom dispatch so `GGML_RDNA3_UPSTREAM_GDN_FUSE=1` cannot skip RMSNorm/softplus/sigmoid normalization.
4. Added HIP env gates (both default `0`): `GGML_RDNA3_QSA_UPSTREAM_ROWS` and `GGML_RDNA3_UPSTREAM_GDN_FUSE`.

### Post-Merge RX 7900 XT A/B (`GSQ-RCO IQ3_S` + `v5-gsq` + `LUT v5` + `AK T=1.2`)

> **Note:** Upstream [`fattn.cu`](../../docs/ENV_FLAGS.md) restricts `kv_rows` to `GGML_CUDA_CC_IS_NVIDIA`, so `M0` and `M1` exercised the same Wave 18 + Wave 20A RDNA3 path across two independent runs.

| Build / Flags | `63.3K` Decode / Prefill | `120K` Decode / Prefill | `REAL-12` Decode | `REAL-12` Step | Peak VRAM / GTT |
|---|---:|---:|---:|---:|---|
| **Pre-merge `0dd6fc8a8`** | `273.66` / `2,956.08 t/s` | `289.55` / `2,796.79 t/s` | `236.89 t/s` | `12.00 ms` | `17.6–18.4 GiB` / `82–92 MiB` |
| **Post-merge `M0` (`GDN_FUSE=0`, run 1)** | `263.01` / **`3,044.54 t/s`** | `252.06` / **`2,875.55 t/s`** | **`239.93 t/s`** (`+1.3%`) | **`11.94 ms`** | **`17.1–17.8 GiB` / `70.1 MiB`** |
| **Post-merge `M1` (`GDN_FUSE=0`, run 2)** | **`275.81`** / **`3,033.48 t/s`** | `258.58` / **`2,865.99 t/s`** | **`243.79 t/s`** (`+2.9%`) | **`12.03 ms`** | **`17.1–17.8 GiB` / `70.1 MiB`** |
| **Post-merge `M2_gdn_pro` (`GDN_FUSE=1`)** | `261.05` / `3,049.19 t/s` | `261.77` / `2,865.77 t/s` | `233.36 t/s` (`-1.5%`) | `12.24 ms` | `17.1–17.8 GiB` / `70–90 MiB` |

* **Verdict:** Keep **`GGML_RDNA3_UPSTREAM_GDN_FUSE=0`** and **`GGML_RDNA3_QSA_UPSTREAM_ROWS=0`** (default on HIP). Our Wave 20A NT-load GDN kernel outperforms upstream's GDN prologue on `gfx1100` (`11.94–12.03 ms/step` vs `12.24 ms/step`), while the upstream merge delivers **`-524 to -535 MiB` VRAM**, **`+2.5–3.0%` prefill**, and **`239.93–243.79 t/s` on `REAL-12` (`+17.4%` vs Base v2)**.

---

## Artifacts
* [`data/stage5_bench/`](data/stage5_bench/) — Stage 5 `Base v2` vs `v4` vs `v5-gsq` JSON benchmarks.
* [`data/merge_ab/`](data/merge_ab/) — Post-merge `M0` / `M1` / `M2_gdn_pro` JSON benchmarks.
* [`data/wise_ft.json`](data/wise_ft.json), [`data/history.json`](data/history.json), [`data/vocab_remap_98304_v5.json`](data/vocab_remap_98304_v5.json) — `v5` validation, WiSE-FT sweep, and LUT OOV stats.
* [`tools/plot_full_journey.py`](tools/plot_full_journey.py) — Generates [`docs/full_journey_from_stock_hip.png`](../../docs/full_journey_from_stock_hip.png).
