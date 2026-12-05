# Wave 14: Local LLM GPU Optimizer v2.0 & RDNA3 (`gfx1100`) Bit-Exact Kernel Breakthroughs

**Hardware:** AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, 20,464 MiB GDDR6 @ 1324 MHz, ~756 GB/s effective BW, 282–290 W cap, −60 mV undervolt)  
**Target Model:** `Qwen4-35B-A3B-UD-IQ3_S` + `Qwen4-35B-A3B-DFlash2-Q6_K` (`nmax=3`, `-ctk q5_0 -ctv q4_0`, `-ub 512`, `CHUNK=512`)  
**Engine:** `llama.cpp-rocm` (`wave12-qwen4-opt`)

## Summary of Validated Gains (vs Wave 13 Baseline)

All Wave 14 optimizations were discovered using the new **Local LLM GPU Optimizer v2.0** modular framework (`skills/local-llm-gpu-optimizer/`), verified on `gfx1100` hardware with **9/9 bit-exact SHA-256 greedy parity** (`--temp 0`), **zero extra VRAM**, **zero GTT spill**, and **formal paired statistical validation** (`scripts/stats_validator.py`):

| Context Depth | Wave 13 Avg (`t/s`) | Wave 14 Avg (`t/s`) | Delta (`t/s` / `%`) | Paired `t`-stat / `d` | 95% CI (Bootstrap) | SHA-256 Parity | Prefill (`t/s`) | Peak VRAM / GTT (`MiB`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **`d=0`** (`ctx=8K`, 3 core) | `128.74` | **`133.72`** | **`+4.98` (`+3.87%`)** | `t=5.05`, `d=2.91` | `[+3.50, +6.85]` | **3/3 EXACT** | `pp2048: 3,758.2` | `18,864.1 / 172.7` |
| **`62.8K`** (`ctx=64K`, 3 core) | `104.58` | **`107.77`** | **`+3.19` (`+3.05%`)** | `t=8.34`, `d=4.82` | `[+2.46, +3.75]` | **3/3 EXACT** | **`3,042.0`** (`+4.9%`) | `19,376.1 / 172.7` |
| **`120K`** (`ctx=128K`, 3 core) | `94.34` | **`96.94`** | **`+2.60` (`+2.76%`)** | `t=5.47`, `d=3.16` | `[+1.93, +3.52]` | **3/3 EXACT** | **`2,818.9`** | `19,956.7 / 172.7` |
| **Combined (`n=9` paired)** | `109.22` | **`112.81`** | **`+3.59` (`+3.21%`)** | **`t=7.33`, `d=2.44`** | **`[+2.78, +4.58]`** | **9/9 EXACT** | **+3–5% prefill** | **0 extra VRAM** |

Energy efficiency (`tok/J`) improved **`+6%` to `+10%`** across all depths because active decode power dropped from `~185 W` to `~172–180 W` while throughput rose (e.g., `reasoning @ d=0`: **`168.25 t/s` at `172.8 W` = `0.974 tok/J`**).

## Accepted Optimizations

### 1. C06 — Bit-Exact 5-Op Zero-Carry Sign Negation for HIP `IQ2_S` / `IQ3_S`
- **Files:** `ggml/src/ggml-cuda/vendors/hip.h`, `vecdotq.cuh`, `mmq-load-tiles.cuh`, `mmq-few.cu`
- **Discovery:** On AMD HIP, `__vcmpne4` + `__vsub4` are software-emulated (~21 VALU ops per 4 weights = ~168 ops per 32-weight block). Because every byte in `iq2s_grid` (`{8, 25, 43}`) and `iq3s_grid` (`{1, 3, ..., 15}`) is strictly in `[1, 127]`, 2's-complement negation `(grid ^ mask) + s` has mathematically **zero byte-to-byte carry**.
- **Formula:**
  ```cpp
  const uint32_t s = __umul24(nibble4 & 0x0Fu, 0x00204081u) & 0x01010101u;
  const uint32_t m = (s << 8) - s;
  return (int)((((uint32_t)grid) ^ m) + s);
  ```
- **Verification:** Exhaustively proven bit-exact across all `32,768` sign × grid combinations on CPU and `gfx1100` GPU (`0` errors). Drops `mul_mat_vec_q_moe<IQ3_S>` VGPRs `74 -> 68` and accelerates **both decode (MoE `IQ3_S`/`IQ2_S`) and prefill (`pp2048: 3,758 t/s`, `62.8K prefill: 3,042 t/s`)** for all AMD HIP GPUs.

### 2. C07 — Batched Multi-Column Weight-Reuse MMVQ (`Q6_K` & `Q8_0`, `ncols_dst >= 2`)
- **File:** `ggml/src/ggml-cuda/mmvq.cu`
- **Discovery:** Post-Wave-13 `libhip_trace.so` showed `mul_mat_vec_q<Q6_K, 4>` (`4.36 ms/step`, #1 kernel), `Q6_K, 3` (`0.55 ms/step`), and `Q8_0, 4` (`1.15 ms/step`) totaled **`6.06 ms/step` (19.4% of GPU time)** while redundantly loading and unpacking the exact same weight block `ncols_dst` times (`3×`–`4×`) across speculative columns.
- **Transformation:** `vec_dot_q6_K_q8_1_batched` and `vec_dot_q8_0_q8_1_batched` load and unpack each weight block **once** across all `c = 0..ncols_dst-1` columns, convert 6-bit unsigned `[0..63]` weights to signed `int8` `[-32..31]` in 2 single-cycle ops `((raw + 0x60606060u) ^ 0x80808080u)` (halving `v_dot4_i32_i8` calls from `32` to `16`!), and use explicit `fmaf` ordering to preserve **0-ULP bit-exact parity** with upstream `vecdotq.cuh`.
- **Hardware audit (`llvm-readobj`):** `Q6_K B=4` dropped `51 -> 48 VGPRs`, `Q8_0 B=4` dropped `33 -> 27 VGPRs`, `0` spill.

### 3. C04 — DFlash2 Prefix Vocabulary Trim (`GGML_RDNA3_DFLASH2_VOCAB_TRIM=98304`)
- **File:** `src/models/dflash.cpp` (`build_logits`)
- **Discovery:** Qwen4's 248,320-token vocabulary stores 97.3% of its base ASCII/English/code tokens (`90,776` tokens) in `[0..98303]` and **zero** ASCII/code tokens in `[98304..131071]`. Slicing `output.weight` (`Q6_K`, 417 MiB) via zero-copy `ggml_view_2d` to `98,304` rows skips `252 MiB` of LM-head reads and `60%` of `top_k_radix` per draft step while keeping target model outputs 100% bit-exact (target LM head evaluates full `248,320`).
- **Standalone A/B (`d=0`, `n=5`):** `+2.95 t/s` (`+2.44%`, `t=3.76`, `d=1.68`, `CONFIRMED_WIN`), identical `E[A]` and SHA-256 on all English/code/reasoning/tool prompts. Enabled by default in `llm-hip-qwen4-64` (override via `GGML_RDNA3_DFLASH2_VOCAB_TRIM=0`).

### 4. C03 — Opt-In `ngram-mod,draft-dflash2` Chaining (`llm-hip-qwen4-64 --ngram`)
- **Result (`d=0`):** Massive **`+45.5%`** win on code refactoring/editing (`edit_copy`: `123.24 -> 179.34 t/s`, `0.982 tok/J`, bit-exact hash `09c2c11f4079fee9`) with zero overhead on `coding`/`reasoning`/`pt_br`. Because `ngram-mod` can misfire on repetitive JSON schemas (`tool_call`: `-12.6%`), it is exposed as an opt-in `--ngram` mode in `llm-hip-qwen4-64`.

### 5. C05 — Live 5 Hz Hardware Telemetry Audit
- **Measured under active load (`d=0`, `62.8K`, `120K`, `llama-bench`):**
  - Decode runs at `2760–2796 MHz` SCLK, `1324 MHz` MCLK, `2000 MHz` FCLK, `172–185 W` (well below `282–290 W` PPT cap), `48–65 °C` junction / `59–70 °C` memory (**zero power or thermal throttling during decode**).
  - Long-context prefill (`62.8K` / `120K`) averages `250 W` (peaking `280–293 W`), `2709–2724 MHz` SCLK, `68–71 °C`.
  - Sysfs DPM controls are read-only for unprivileged users (`sysfs_writable: false`), confirming tuning must be configured via LACT/system profile if adjusting power cap for prefill.

## Rejected Experiments (Reverted Cleanly)

| ID | Hypothesis | Result | Root Cause & Lesson |
|---|---|---|---|
| **C08** | `fattn-vec` `D=256`: `nthreads_KQ_q=16` (`256->151 VGPRs`) + `cols_per_block=4` (`228 VGPRs, 80B scratch`) | `B=4`: `100.21 t/s` (`22.5 ms/st`) vs `104.58 t/s`; `B=2 kq16`: `100.97 t/s` (`21.65 ms/st`, 1-ULP split-K/reduction drift) | `ncols=4` spilled `80B` scratch + `32×` more warp shuffles (`16` iters × 4 shuffles vs `2` iters × 1 shuffle). Reverted cleanly. |
| **C10** | `mmvq.cu`: `rows_per_block=2` for RDNA3 `Q6_K`/`Q8_0` (`ncols_dst=2..4`) | `134.11` vs `134.46 t/s` (`-0.35 t/s`, saved ~3 W) | Halving grid blocks reduced CU wave distribution across 84 CUs on `M=512..2048` projections. Reverted cleanly. |
| **C11** | `mmvq.cu`: `nwarps=4` for RDNA3 `Q6_K` (`ncols_dst=2..4`) | `124.70` vs `134.46 t/s` (`-9.76 t/s`, `+1.0 ms/step`) | At `K=2048` (`8` Q6_K blocks), `4` warps leave only `2` loop iterations while doubling shared-memory reduction barrier cost. `nwarps=2` is exact RDNA3 optimum. Reverted cleanly. |

## Artifacts & Data

- Raw benchmark & telemetry JSONs: [`data/`](data/)
- Modular v2.0 Skill & Corrected Mathematical Toolbox: [`../../skills/local-llm-gpu-optimizer/`](../../skills/local-llm-gpu-optimizer/SKILL.md)
- Updated production launcher: [`../wave12-qwen4-ple-fusions/llm-hip-qwen4-64`](../wave12-qwen4-ple-fusions/llm-hip-qwen4-64)
