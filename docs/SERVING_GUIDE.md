# RDNA3 (`gfx1100`) Serving Guide

A practical setup and tuning guide for running **Qwen4-35B-A3B** (and **Qwen3.8-27B**) at peak speed on consumer and workstation AMD RDNA3 GPUs (**RX 7900 XT / XTX / GRE**, **Radeon PRO W7800 / W7900**).

---

## 1. System & Hardware Requirements

- **OS & Driver:** Linux with **ROCm/HIP 7.x** (`/opt/rocm`) and `libjemalloc` (`jemalloc` package — prevents ROCm queue alignment faults under glibc).
- **GPU:** AMD RDNA3 `gfx1100` (Navi 31). Other architectures fall back cleanly to stock `ggml-hip`.
- **Host RAM:** **≥ 24–32 GiB** recommended for Qwen4-35B-A3B (`--lazy-mode off` keeps the `11.3 GiB` PLE n-gram table 100% resident in RAM instead of thrashing disk).

| GPU (`gfx1100`) | VRAM | Recommended Context & Draft | Notes |
|---|---:|---|---|
| **RX 7900 XT** *(reference)* | **20 GB** | `64K` or `128K` + `DFlash2-Q6_K` (`-ub 512`) | Keep peak VRAM **≤ 19.5 GiB** with a desktop active (AMDGPU `NO_VMM=1` / `--fit off` crashes hard if VRAM overflows). |
| **RX 7900 XTX** | **24 GB** | `128K` + `DFlash2-Q6_K` or `Q8_0`, or `--parallel` up to `192K` | +4 GB headroom enables GPU vision (`--vision-gpu`) at 128K or larger multi-agent KV pools. |
| **RX 7900 GRE / W7800** | **16–32 GB** | `16 GB` needs smaller quant (`IQ2_XXS`/`IQ2_S`) or `32K` ctx; `32 GB` W7800 fits 128K easily | Same ISA (`gfx1100`), fewer CUs (80/70 vs 84); verify whether `K=3` remains optimal. |
| **Radeon PRO W7900** | **48 GB** | Full `128K–256K`, `Q8_0` draft, multi-slot `-np 4` | Full 96 CUs + 48 GB VRAM — no 20 GB cliff. |

---

## 2. Build in One Command

```bash
git clone https://github.com/coutinhomarco/rdna3-customkernel.git
cd rdna3-customkernel
scripts/build-qwen4.sh
```

This clones [`coutinhomarco/llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt` branch, Waves 1–25, commit `1c6df2aff`) and compiles `./llama.cpp-rdna3/build/bin/llama-server` with `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGPU_TARGETS=gfx1100` and the exact Flash Attention quant matrix.

---

## 3. Preparing Model & Draft Weights (Qwen4-35B-A3B)

1. **Target model (pick one):**
   - **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`, recommended on 20 GB RX 7900 XT):** ~2.19 GiB smaller GPU footprint than `UD-IQ3_S` (plus `-530 MiB` extra VRAM headroom from the Wave 25 upstream `ggml-alloc` merge), unlocking **`128K -np 2 + GPU Vision`** (`18.72 GiB` VRAM) and **`256K + GPU Vision`** (`19.99 GiB` VRAM) at `-ub 512`, with `289.6 t/s` decode at `120K` using `DFlash2-Q6_K-v5-gsq`.
   - **`Qwen4-35B-A3B-UD-IQ3_S`:** 2-shard GGUF (`~17.5 GiB` GPU weights + `11.3 GiB` CPU PLE table; pass the `00001-of-00002.gguf` shard to `MODEL=`).
2. **Speculative drafter (pick one):**
   - **Option 1 — `DFlash2-Q6_K-v5-gsq` + `vocab_remap_98304_v5.bin` (recommended for `GSQ-RCO`):** On-policy post-trained for `GSQ-RCO-IQ3_S` (`Adaptive-K T=1.2`, `31.6×` lower PT-BR OOV; [`outputs/wave25-dflash2-v5-upstream-merge/`](../outputs/wave25-dflash2-v5-upstream-merge/README.md)). Hits `275.8 t/s` (`63.3K`), `289.6 t/s` (`120K`), `268.0 t/s` (`Agent-12`), and `243.8 t/s` (`REAL-12`).
   - **Option 2 — `DFlash2-Q6_K-v2` (out-of-the-box baseline):** Convert `RadixArk/Qwen4-35B-A3B-Dflash2` using [`outputs/wave16-kernel-fusion-dispatch-reduction/tools/reconvert_dflash2.py`](../outputs/wave16-kernel-fusion-dispatch-reduction/tools/reconvert_dflash2.py) so `dflash.attention.causal = true` and `dflash.target_layers = [20,24,28,32,36]`, then quantize to `Q6_K` (`320 MiB`).
   - **Option 3 — Built-in MTP (`--mtp`, zero extra download):** Uses the target's built-in MTP head (`n_max=2`). Slower than `DFlash2` (`~118 t/s` vs `~275+ t/s`), but requires no separate `DRAFT` file.

---

## 4. Recommended Serving Profiles

All profiles export the full Wave 12–25 `GGML_RDNA3_*` flag set (`v5-gsq` + `LUT v5` + `AK T=1.2`) via [`scripts/run-qwen4.sh`](../scripts/run-qwen4.sh).

### A. Daily Interactive Coding (64K, fastest single-agent)
```bash
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf \
scripts/run-qwen4.sh --64k --ngram --probabilistic
```
- Uses the Qwen4 precise-coding sampling preset (`temp=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0`, `reasoning_effort=low`).
- `--ngram` chains zero-copy `ngram-mod` (`n-match 12, n-min 3, n-max 3`) in front of `DFlash2` — big wins on code edits, diffs, and tool-call JSON with zero latency overhead.
- `--probabilistic` enables `--spec-draft-sampling probabilistic`, substantially raising coding acceptance length under `temp=0.6` sampling without changing the target output distribution.

### B. Full 128K / 256K Context Coding (with GPU Vision on `GSQ-RCO IQ3_S`)
```bash
# 128K context (GSQ-RCO IQ3_S or UD-IQ3_S):
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf \
scripts/run-qwen4.sh --128k --ngram --probabilistic

# 256K context + GPU Vision on 20 GB RX 7900 XT (GSQ-RCO IQ3_S, 19.99 GiB VRAM, -ub 512):
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v5-gsq.gguf \
MMPROJ=/path/to/mmproj-Q8_0.gguf \
scripts/run-qwen4.sh --256k --vision-gpu --ngram --probabilistic
```
- Peak VRAM: `~19.98 GiB` on a 20 GB RX 7900 XT (keep VRAM-heavy desktop apps closed when running at full 128K).

### C. Parallel Subagents / Multi-Agent Coding (`-np 2`)
```bash
MODEL=/path/to/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf \
scripts/run-qwen4.sh --parallel --ngram --probabilistic
```
- Expands to `-np 2 --kv-unified -c 131072 --cache-ram 8192`:
  - Two concurrent agent slots share a unified `128K` KV pool (e.g., two `64K` subagents or one `96K` + one `32K` agent).
  - `--cache-ram 8192` keeps up to `8 GiB` of prompt checkpoints in host RAM so switching between agents / conversations restores instantly without re-prefilling.
  - **20 GB VRAM warning:** Do **not** raise `-c` above `131072` with `-np 2` on a 20 GB RX 7900 XT (`-np 2 -c 131072` sits at `~19.4–19.8 GiB`; pushing to `224K` with `--fit off` overflows physical VRAM and triggers an AMDGPU reset). On a **24 GB RX 7900 XTX**, you can safely pass `-- -c 196608`.

### D. Reproducible 0-ULP Benchmarking
```bash
MODEL=/path/to/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf \
scripts/run-qwen4.sh --64k --greedy

# In another terminal:
python3 scripts/quick-bench.py
```

---

## 5. Verifying Custom Kernels Are Active

1. **Check fusion counters:** Run with `GGML_RDNA3_FUSION_STATS=1` to print per-kernel fusion hit counts to `stderr`.
2. **Check VRAM & GTT spill (Linux):**
   ```bash
   cat /sys/class/drm/card*/device/mem_info_vram_used
   cat /sys/class/drm/card*/device/mem_info_gtt_used
   ```
   Healthy steady-state GTT is `~75–150 MiB`. If GTT climbs into the gigabytes, reduce `-c` or switch to `DFlash2-Q4_K_M` (`230 MiB`).
3. **Lock clocks for clean A/B benchmarks:** `rocm-smi --setperflevel high` (optional; eliminates cold-boost variance).
