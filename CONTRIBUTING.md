# Contributing

This repo is a lab notebook plus a patch set. The most valuable contributions are **measurements from other
cards/ROCm versions** and **fidelity reports**; kernels come second.

## Report your results (most useful)

Open an issue titled `[results] <GPU> / ROCm <ver> / <distro>` with:

1. `rocminfo | grep -E "Name:|gfx"`, ROCm/HIP version, kernel version, power/clock profile (LACT/`rocm-smi`).
2. Which model + draft GGUFs (exact filenames/quants) and the launch command (or `scripts/run-server.sh` args).
3. Output of `python3 scripts/quick-bench.py` for **stock** (no `GGML_RDNA3_*` vars) and **patched**, same
   context size and `--n-predict`, plus peak VRAM (`rocm-smi --showmeminfo vram`).
4. Whether the generated text SHA matched between stock and patched (`EXACT=1`).
5. Any crash: the last 50 lines of server output and `dmesg | grep -i amdgpu`.

## Send a kernel change

- Base it on `patches/…over-upstream-e6d624b9a.patch` (apply it to upstream `e6d624b9a`, then commit on top).
- Every new kernel must ship **behind an opt-in `GGML_RDNA3_*` env flag** that defaults to the stock path.
- Include: isolated microbenchmark (before/after µs and GB/s), `0` VGPR scratch spills
  (`--save-temps`/`.private_segment_fixed_size`), and an end-to-end A/B with identical greedy output SHA
  (or an explicit, measured error bound if it is not bit-exact).
- Put write-ups in `outputs/<wave-or-topic>/README.md` with the raw JSON next to it.

## Style

- Numbers always come with context size, `-ub`, `--n-predict`, draft config and commit/flags.
- Prefer tables with the baseline column included; say when a gain is within run-to-run noise (≈1–2 %).
- Negative results are welcome — see [docs/RDNA3_LESSONS.md](docs/RDNA3_LESSONS.md).
