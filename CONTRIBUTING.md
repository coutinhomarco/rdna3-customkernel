# Contributing

This repository is a reproducible engineering lab notebook and patch set for RDNA3 (`gfx1100`) LLM inference. The most valuable contributions are **hardware reports from other RDNA3 cards / ROCm versions**, **parity audits**, and **isolated, flag-gated kernel patches**.

---

## 1. Reporting Results from Your GPU

Open an issue titled `[results] <GPU> / <Model> / ROCm <ver> / <distro>` with:

1. **System info:** `rocminfo | grep -E "Name:|gfx"`, ROCm/HIP version, Linux kernel, and power/clock profile (`rocm-smi` / LACT).
2. **Model & launch command:** Exact GGUF filenames/quants for target and draft models, context depth (`-c`, cached tokens), `-ub`, `--spec-draft-n-max`, and launcher used (`scripts/run-qwen4.sh` or `scripts/run-server.sh`).
3. **Unprofiled A/B numbers:** Same binary with flags OFF vs ON (report `predicted_per_second`, median/P95 `step_total_ms` if `SPEC_TIMING_FILE` is enabled, draft acceptance, and peak VRAM/GTT from `/sys/class/drm/card*/device/mem_info_{vram,gtt}_used`).
4. **Parity:** Greedy (`temp=0, top_k=1`) output SHA-256 comparison between stock and patched.
5. **Crash logs (if any):** Last 50 lines of `llama-server` output and `dmesg | grep -i amdgpu`.

---

## 2. Submitting a Kernel or Runtime Patch

- **Patch base:** Target either the **Qwen4-35B-A3B** pre-patched fork ([`coutinhomarco/llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3), `rdna3-opt` branch) or the **Qwen3.8-27B** consolidated patch (`patches/rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch`). Keep one workstream per isolated commit/patch.
- **Flag gating:** Every new kernel or runtime change must live behind a `GGML_RDNA3_*` environment variable so toggling it OFF executes the exact prior path.
- **Four-gate verification (see [docs/BENCHMARKING.md](docs/BENCHMARKING.md)):**
  1. Unprofiled A/B timing (`step_total_ms` median & P95, `tok/s`) — never gate on `roctracer` wall time.
  2. `0 B` VGPR register spill verified via `llvm-objcopy` + `llvm-readobj --notes` (`.private_segment_fixed_size = 0`).
  3. 0-ULP greedy SHA-256 parity (or explicit measured `max_abs_err` bound if near-exact).
  4. Zero extra VRAM-to-GTT spill on 20 GB cards at 64K/128K.
- **Documentation:** Add the write-up, raw JSONs, and incremental `.patch` under `outputs/<wave-or-topic>/`, register flags in [docs/ENV_FLAGS.md](docs/ENV_FLAGS.md), and document negative results in [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md).

---

## 3. Style

- Always report numbers alongside context depth, `-ub`, `--n-predict`, draft configuration, and commit/flag state.
- Include the baseline column in every table and note when deltas fall within ~1–2% run-to-run noise.
- Negative results are first-class engineering data — document them with the same rigor as wins.
