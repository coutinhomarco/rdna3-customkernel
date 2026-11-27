# Wave 6: Decode-Once Quantized MatVecs, Inline `Q8KPanel32` & `IQ4_XS` Software-Pipelined Prefetch (`gfx1100`)

Wave 6 attacks the two largest steady-state decode buckets remaining after [Waves 1–5](../wave1-5-fusions/README.md): quantized `rowwave` MatVecs (`39.2%` of GPU time) and `IQ4_XS` `act_panel` (`22.4%` of GPU time) on AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, 756.9 GB/s shader read ceiling, ROCm/HIP 7.2.4) running `Qwen3.8-27B-UD-IQ4_XS.gguf` + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`K=q5_0`, `V=q4_0`).

## Summary of Results (HIP Graphs ON, `n_predict=384`, 100% Bit-Exact)

Counterbalanced A/B/C/C/B/A trials (`Control` = `llm-hip-64` vs `Wave 5` vs `Wave 6`) on the same binary, toggled via opt-in `GGML_RDNA3_*` flags:

| Workload | Control (`llm-hip-64`) | Wave 5 | **Wave 6** | Wave 6 vs Wave 5 | **Wave 6 vs Control** | Output SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| 10K Prefill (`prompt_tps`) | 928.33 | 932.67 | **933.60** | +0.10% | **+0.57%** | — |
| 10K Cold Copy (`tok/s`) | 89.57 | 96.85 | **101.06** | **+4.35%** | **+12.83%** | `155cc01385d9b815` (all 6 runs) |
| 10K Cached Copy (`tok/s`) | 83.89 | 91.17 | **94.67** | **+3.84%** | **+12.86%** | `e8501a40c5282f82` (all 6 runs) |
| 10K Coding (`tok/s`) | 71.30 | 77.46 | **80.62** | **+4.09%** | **+13.09%** | `4980be687f1e9267` (all 6 runs) |
| 54K Prefill (`prompt_n=53839`) | 797.13 | 800.44 | **799.42** | -0.13% | +0.29% | — |
| 54K Coding (`tok/s`) | 67.92 | 72.19 | **74.72** | **+3.50%** | **+10.01%** | `f8205de051c9692e` (all 3 runs) |

### Numerical Verification (Control vs Wave 6)
- 128-token exact greedy logprob comparison: **`128/128` exact tokens**, **`max|Δlogprob| = 0.000000`**, `content_identical = True`.
- Every 384-token benchmark output matches the Control SHA-256 bit-for-bit across all 10K and 54K runs.

## Cumulative Gain from Pure Stock Upstream `llama.cpp` (`e6d624b9a`, Zero Custom Kernels)

Measured on the same card (`-c 65536 -ub 512`, `n_predict=384`) against untouched upstream `llama.cpp` (`e6d624b9a`, both `--device Vulkan0` and `--device ROCm0` with all custom `GGML_RDNA3_*` / `LLAMA_SHARE_RS_SLOTS` flags disabled) as well as the prior GitHub repo best (`shared-slots`, Nov 26):

| Workload | Stock Vulkan (0 custom) | Stock HIP (0 custom) | Prior Repo Best (`shared-slots`) | **Wave 6 HIP** | **Wave 6 vs Stock Vulkan** | **Wave 6 vs Stock HIP** | **Wave 6 vs Prior Repo** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **10K Prefill** (`10,101` tok) | 681.24 | 910.33 | 929.91 | **928.86** *(935.42 A/B)* | **+36.3%** | +2.0% | +0.6% |
| **10K Cold Copy** | 77.21 | 78.15 | 89.57 | **99.76** *(101.34 A/B)* | **+29.2%** | **+27.7%** | **+13.1%** |
| **10K Cached Copy** | 82.30 | 75.55 | 84.09 | **94.03** *(94.91 A/B)* | **+14.3%** | **+24.5%** | **+12.9%** |
| **10K Coding** (`n=384`) | 65.46 | 62.01 | 71.34 | **80.58** *(80.63 A/B)* | **+23.1%** | **+29.9%** | **+13.0%** |
| **54K Prefill** (`53,839` tok) | 522.93 | 685.04 | 796.56 | **797.75** *(800.20 A/B)* | **+52.6%** | **+16.5%** | +0.5% |
| **54K Follow-up Prefill** (`488` tok) | 325.04 | 447.21 | — | **579.55** | **+78.3%** | **+29.6%** | — |
| **54K Coding** (`n=384`) | 45.43 | 48.80 | 67.91 | **74.72** *(75.06 A/B)* | **+64.5%** | **+53.1%** | **+10.5%** |

*Raw JSON: [`stock-vs-wave6-results.json`](stock-vs-wave6-results.json) · Script: [`bench_stock_vs_wave6.py`](bench_stock_vs_wave6.py). Draft acceptance rates were virtually identical (`268/454` vs `268/457` on 10K coding; `274/434` vs `274/436` on 54K coding). Parenthesized `(A/B)` values are from the counterbalanced A/B/B/A run against `shared-slots`.*

### 128K Context (`-c 131072 -ub 256`, `GGML_RDNA3_SCORE=5`, `123,324` Prompt Tokens, `n_predict=384`)

| Workload | Stock Vulkan (0 custom) | Stock HIP (0 custom) | Prior Repo Best (`shared-slots`) | **Wave 6 HIP** | **Wave 6 vs Stock Vulkan** | **Wave 6 vs Stock HIP** | **Wave 6 vs Prior Repo** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **123K Cold Prefill** (`123,324` tok) | 329.06 | 429.22 | 614.84 | **620.42** | **+88.5%** | **+44.5%** | +0.9% |
| **123K Coding #1** (`n=384`) | 44.44 | 33.78 | 63.21 | **70.12** | **+57.8%** | **+107.6%** | **+10.9%** |
| **123K Exact Copy** (`n=384`, 306/306 acc) | 57.60 | 50.22 | 89.76 | **98.25** | **+70.6%** | **+95.6%** | **+9.5%** |
| **123K Follow-up Prefill** (`399` tok) | 175.03 | 236.68 | 360.97 | **352.30** | **+101.3%** | **+48.9%** | -2.4% |
| **123K Coding #2** (`n=384`) | 42.30 | 36.20 | 63.65 | **69.84** | **+65.1%** | **+92.9%** | **+9.7%** |
| **Peak VRAM** (20.0 GiB card) | 17.92 GiB | 19.07 GiB | 18.92 GiB | **18.92 GiB** | — | -0.15 GiB | 0.00 GiB |

*Raw JSON: [`bench-128k-results.json`](bench-128k-results.json) · Script: [`bench_128k.py`](bench_128k.py). Wave 6 matches `shared-slots` bit-for-bit on all three 384-token outputs (`e3d2063cf3bbbf41`, `3db62528ba860836`, `5d484cb74601ca64`, identical `draft_acc`/`draft_n`), and all four engines produced the exact same 384-token `Exact Copy` SHA (`3db62528ba860836`, 306/306 accepted).*

## What Wave 6 Adds

1. **Decode-Once Wave32 MatVecs (`GGML_RDNA3_DECODE_ONCE=31`)** — `ggml/src/ggml-hip/rdna3/decode-once.cuh`:
   - Covers `Q4_K` (bit 0), `Q5_K` (bit 1), `Q6_K` (bit 2), `IQ3_S` (bit 3), `IQ3_XXS` (bit 4), and LM-head `Q5_K` (bit 5).
   - Decodes quantized weights, 6-bit scales/mins, and IQ3 grid/sign tables **once** outside the `cols = 4 | 5` loop instead of re-decoding per column.
   - Replaces 4 narrow header loads (`dm` + 3× `u16` scales) with a single 16-byte `global_load_b128` (`unpack_k_hdr`).
   - Replaces quarter-rate `v_mul_lo_u32` scale multiplies with full-rate `__mul24` (`v_mul_i32_i24`) — exact for all K-quant and IQ3 value ranges — and locks FMA operand ordering via `__fmaf_rn`/`__fmul_rn` for 0-ULP bit-exactness against `rowwave`.
   - Uses `waves = 8, rows_per_wave = 2` on large projections (`rows >= 4096`) and `waves = 4, rows_per_wave = 2` on smaller projections (`rows < 4096`).

2. **Coalesced `Q8KPanel32` Activation Layout & Zero-Launch Inline Emission (`GGML_RDNA3_K_PANEL=1`)** — `ggml/src/ggml-hip/rdna3/kpanel-emit.cuh`, `decode-once.cuh`, `common.cuh`, `mmvq.cu`, `norm.cu`, `fwht.cu`, `add-rms.cuh`, `gdn-out.cuh`, `glu-q8.cuh`, `attn-fuse.cuh`:
   - Extends `rdna3_act_cache` (`is_panel` → `uint8_t kind`: `0 = Q8_1`, `1 = IQ4_XS panel`, `2 = Q8KPanel32`).
   - Replaces 30 scattered 32-bit loads of 36-byte `block_q8_1` + 10 `dot2` `dp4a`s per superblock in `Q4_K`/`Q5_K` with **2 fully coalesced `global_load_b128`s** per column (`uint4 u` + `Q8KPanelMeta32{float d8_0, d8_1; int dot2_0, dot2_1}`), also forcing full-rate FP32 FMAs instead of half-rate `v_fma_mix_f32`.
   - Emits `Q8KPanel32` **inline via wave32 shuffles** inside all 5 upstream producers (`add-rms`, `gdn-out`, `attn-out`, `glu-q8`, and fused `quantize_f32_to_q8_and_kpanel` in `mmvq.cu`), reducing standalone `pack_q8_k_panel32` launches from **617 (`4.65 ms`) → 0 (`0.00 ms`)**.
   - Real-model per-kernel wins (HIP event trace vs Wave 5 `rowwave`):
     - **LM Head `Q5_K` (`248320×5120`, 874.1 MB)**: `1433.8 µs → 1239.0 µs` (**-13.6%**, reaching **705.5 GB/s = 93.2%** of the 756.9 GB/s shader ceiling!)
     - **`Q4_K` (`17408×5120`)**: `120.7 µs → 96.4 µs` (**-20.2%**)
     - **`Q4_K` (`5120×6144/17408`)**: `65.9 µs → 53.5 µs` (**-18.8%**)
     - **`Q4_K` (`10240×5120`)**: `70.1 µs → 57.6 µs` (**-17.8%**)
     - **`Q5_K` (`17408×5120`)**: `116.7 µs → 108.1 µs` (**-7.3%**)
     - **`IQ3_S` (`17408×5120` / `5120×17408`)**: `89.0 / 88.3 µs → 84.7 / 82.7 µs` (**-4.8% / -6.4%**)
     - **`IQ3_XXS` (`17408×5120` / `5120×17408`)**: `86.3 / 86.4 µs → 82.6 / 81.6 µs` (**-4.3% / -5.6%**)

3. **`IQ4_XS` `act_panel` Software-Pipelined `down_proj` (`GGML_RDNA3_PANEL_OPT=1`)** — `ggml/src/ggml-hip/rdna3/panel.cuh`:
   - Combines `block_iq4_xs` header (`d + scales_h + scales_l`) into a single `global_load_b64` and double-buffers tile `t+1` loads ahead of tile `t`'s `cols = 4 | 5` `dp4a` loop with `waves = 8` on long-K `down_proj` matrices (`k >= 10240`, 42 layers), cutting `5120×17408` `IQ4_XS` from `~86.5 µs → 82.6 µs` (**-4.5%**).

## Steady-State Decode GPU Profile (Wave 6)

From [`wave6-final-trace.txt.zst`](wave6-final-trace.txt.zst) (steady-state `cols = 4 | 5` decode, `312.61 ms` across `11,129` launches):

| Bucket | Time (ms) | Share | Launches |
|---|---:|---:|---:|
| `IQ4_XS` `act_panel` (incl. `dot_pf`) | 73.21 | 23.42% | 1,368 |
| `Q4_K`/`Q5_K` Coalesced Panel (Wave 6) | 67.24 | 21.51% | 996 |
| Decode-Once `IQ3`/`Q4`/`Q5`/`Q6` (Wave 6) | 40.04 | 12.81% | 642 |
| `IQ4_XS` Fused SwiGLU | 39.41 | 12.61% | 248 |
| Fused Norms (`Add+RMS` / `GDN-Out`) | 17.12 | 5.48% | 1,715 |
| Other (`binbcast` / DFlash / sampling) | 13.70 | 4.38% | 1,596 |
| Quantize / Pack / Gate+Quant | 12.66 | 4.05% | 1,483 |
| GDN Recurrent Scan | 9.86 | 3.15% | 432 |
| QK-Fuse / Attn-Out / RoPE | 9.80 | 3.14% | 908 |
| `rowwave` Other Quants (`IQ2`/`Q3`/`Q2`) | 8.78 | 2.81% | 104 |
| GDN Alpha/Beta Projections | 5.97 | 1.91% | 384 |
| Copies / Gathers / KV Scatters | 5.71 | 1.83% | 582 |
| GDN Conv1d Super-Fusion | 4.80 | 1.54% | 440 |
| Full Flash Attention (short ctx) | 2.73 | 0.87% | 214 |
| Stock MatVec Fallbacks | 1.57 | 0.50% | 17 |

## Runtime Flags (Full Waves 1–6 Stack)

```sh
export GGML_RDNA3_DECODE=1 GGML_RDNA3_REUSE=3 GGML_RDNA3_SWIGLU=4 \
       GGML_RDNA3_MERGE=1 GGML_RDNA3_PREFILL=12 GGML_RDNA3_TUNED_PREFILL=1 \
       GGML_RDNA3_CONV_CONCAT=3 GGML_RDNA3_RMS_WAVE=1 GGML_RDNA3_SOFTPLUS_GATE=2 \
       LLAMA_SHARE_RS_SLOTS=1
export GGML_RDNA3_ACT_CACHE=1 GGML_RDNA3_ADD_RMS=2 GGML_RDNA3_CONV_NORM=1 \
       GGML_RDNA3_GDN_AB=1 GGML_RDNA3_GLU_Q8=1 \
       GGML_RDNA3_GDN_OUT=1 GGML_RDNA3_ATTN_FUSE=1 GGML_RDNA3_ROWWAVE_EXT=1 \
       GGML_RDNA3_GDN_STATE=1 GGML_RDNA3_CONV_SUPER=1 GGML_RDNA3_QK_FUSE=1 \
       GGML_RDNA3_DECODE_ONCE=31 GGML_RDNA3_K_PANEL=1 GGML_RDNA3_PANEL_OPT=1
```

## Files in This Directory
- [`wave6-over-wave5.patch`](wave6-over-wave5.patch) — Incremental Wave 6 diff over Wave 5 (`84297a1b6..e533bea12`)
- [`wave1-6-over-llm-hip-64.patch`](wave1-6-over-llm-hip-64.patch) — Complete cumulative Waves 1–6 diff over Astra `llm-hip-64` (`7654245e8..e533bea12`)
- [`wave6-results.json`](wave6-results.json) — Raw counterbalanced 10K & 54K JSON timings + bit-exactness check
- [`stock-vs-wave6-results.json`](stock-vs-wave6-results.json) — Raw 10K & 54K comparison against pure stock upstream Vulkan & HIP (`e6d624b9a`, zero custom kernels)
- [`bench-128k-results.json`](bench-128k-results.json) — Raw 128K (`-c 131072 -ub 256`, `123,324` prompt tokens) 4-way comparison + peak VRAM
- [`wave6-final-trace.txt.zst`](wave6-final-trace.txt.zst) — Compressed HIP event trace for Wave 6
- [`bench_wave6.py`](bench_wave6.py), [`bench_stock_vs_wave6.py`](bench_stock_vs_wave6.py), [`bench_128k.py`](bench_128k.py), [`verify_wave6.py`](verify_wave6.py) — Benchmark & per-quant verification scripts
