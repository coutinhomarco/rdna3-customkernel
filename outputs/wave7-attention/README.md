# Wave 7: Long-Context Decode Attention (`attention_v7`) & Partial-Tile Prefill (`bulk_tile` Tail) (`gfx1100`)

Wave 7 targets the #1 bottleneck exposed by GPU profiling Wave 6 at 64K (`13.9%` of decode, `35.4%` of late prefill) and 128K (`23.0%` of decode, `51.9%` of late prefill) on AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs / 42 WGPs, 756.9 GB/s shader read ceiling, ROCm/HIP 7.2.4) running `Qwen3.8-27B-UD-IQ4_XS.gguf` + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`K=q5_0`, `V=q4_0`).

## Summary of Results (`n_predict=384`, HIP Graphs ON)

### 128K Context (`-c 131072 -ub 256`, `GGML_RDNA3_SCORE=5`, `123,324` Prompt Tokens)

| Workload | Stock Vulkan (0 custom) | Stock HIP (0 custom) | Prior Repo (`shared-slots`) | Wave 6 | **Wave 7 Exact (`v7=4`, 0-ULP)** | **Wave 7 Fast (`v7=1 + tail=1`)** | **Wave 7 Fast vs Wave 6** | **Wave 7 Fast vs Stock HIP / Vulkan** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **123K Exact Copy** (`306/306` acc, identical SHA) | 57.60 | 50.22 | 89.76 | 98.48 | **102.02** (+3.6%) | **106.83** | **+8.5%** | **+112.7% (2.13×) / +85.5%** |
| **123K Coding #1** (`n=384`) | 44.44 | 33.78 | 63.21 | 70.14 | **72.72** (+3.7%) | **76.04** | **+8.4%** | **+125.1% (2.25×) / +71.1%** |
| **123K Short Follow-Up Prefill** (`278 = 256+22`) | 110.82 | 218.49 | 316.64 | 315.36 | 317.04 | **343.76** | **+9.0%** | **+57.3% / +210.2%** |
| **123K Partial-Tail Prefill** (`627 = 2×256+115`) | — | — | — | 362.43 | 362.01 | **412.04** | **+13.7%** | — |
| **123K Coding #2** (`n=384`) | — | — | — | 65.12 | **67.12** (+3.1%) | **67.17** | +3.1% | — |
| **Peak VRAM** (20.0 GiB card) | 17.92 GiB | 19.07 GiB | 18.92 GiB | 18.97 GiB | 18.97 GiB | **18.67 GiB** | **-0.30 GiB** | -0.40 GiB |

### 64K Context (`-c 65536 -ub 512`, `56,050` Prompt Tokens)

| Workload | Wave 6 | **Wave 7 Exact (`v7=4`, 0-ULP)** | **Wave 7 Fast (`v7=1 + tail=1`)** | **Wave 7 Exact vs Wave 6** | **Wave 7 Fast vs Wave 6** |
|---|---:|---:|---:|---:|---:|
| **56K Coding #1** (`n=384`) | 79.03 | **80.56** | **81.64** | **+1.9%** | **+3.3%** |
| **56K Cached Copy** (`n=355–384`) | 83.95 | **85.59** | **92.82** | **+2.0%** | **+10.6%** |
| **56K Short Follow-Up Prefill** (`530 = 512+18`) | 525.07 | 523.16 | **539.56** | -0.4% | **+2.8%** |
| **56K Partial-Tail Prefill** (`1,069 = 2×512+45`) | 600.48 | 599.44 | **614.14** | -0.2% | **+2.3%** |
| **56K Coding #2** (`n=384`) | 74.10 | **75.71** | **81.13** | **+2.2%** | **+9.5%** |

### Numerical Verification
- **`Wave 7 Exact` (`GGML_RDNA3_ATTN_V7=4`)**: **100% 0-ULP bit-exact** across all 128-token logprob checks (`128/128`, `max|Δlogprob| = 0.000000`) AND all six 384-token outputs at 64K (`adcfcdf7d4c22fd0`, `7e1c92986a1d6de4`, `53b78934f93cec7f`) and 128K (`e3d2063cf3bbbf41`, `3db62528ba860836`, `4748df0d69763f54`, identical `draft_acc`/`draft_n`).
- **`Wave 7 Fast` (`GGML_RDNA3_ATTN_V7=1`, `GGML_RDNA3_PREFILL_TAIL=1`)**: `128/128` exact greedy tokens on 10K verification (`content_identical = True`, `max|Δlogprob| = 0.105` from 4-way associative `d`-quarter summing + `exp2f`), and identical 384-token SHA (`3db62528ba860836`, `306/306` acceptance) on 123K Exact Copy.

## What Wave 7 Changes

1. **Long-Context Decode Attention (`GGML_RDNA3_ATTN_V7=1..4`)** — `ggml/src/ggml-hip/rdna3/decode-v7.cuh`, `decode.hip`:
   - Phase ablation of `decode.hip`'s `attention<16, 2, true>` showed that KV HBM expansion already ran at `706.8 GB/s` (`219 µs` @ 121K), while `Q×K^T` (`175 µs`, 12 of 16 waves idle), IEEE `expf` softmax (`111 µs`), scalar `16× ds_load_u16` `P×V` (`161 µs`), per-tile global `in.mask` loads, and uncoalesced epilogue writes dragged effective bandwidth down to `~193–219 GB/s` (`705–800 µs`).
   - **`attention_v7_d4` (`ATTN_V7=1`)**:
     - Eliminates the `16.9 KB` `query` LDS buffer by staging coalesced `float4` `in.q` loads through `values[]` at startup into 4 register-resident `H16 qr[4]` per wave (`32` VGPRs), waking **all 16 waves** in `Q×K^T` (`d_splits = 4`, 4 WMMAs/wave instead of 16).
     - Adds a single-pass race-free 512-thread mask scan per split (skipping 100% of global mask reads on unmasked splits).
     - Switches online softmax to `exp2f` (`v_exp_f32`, cutting softmax `111 µs → 25 µs`), reuses `tile-prefill.cuh`'s `span=4` transposed V layout (`4× H4 ds_load_b64` vs `16× ds_load_u16`), stages `partial` writes through LDS for coalesced `float4` HBM stores, and locks `__attribute__((amdgpu_waves_per_eu(12, 12)))` (`113 VGPRs`, `0 spills`, 3 WGs/WGP = 12 waves/SIMD).
     - Cold-HBM isolated microbenchmark (`KV = 74.4 MB / 155.1 MB`): **`386.6 → 243.6 µs` (-37.0%) at 58K**, **`705.2 → 500.0 µs` (-29.1%) at 121K** (`220 → 310 GB/s`).
   - **`attention_v7_exact` (`ATTN_V7=4`)**: Keeps exact `d = 0..240` WMMA accumulation order and IEEE `expf` while adding coalesced `float4` Q loads, 1-pass mask check, `span=4` transposed V loads, and 12 waves/SIMD — **100% 0-ULP bit-exact** with `+1.9–2.2%` at 64K and `+3.1–3.7%` at 128K.

2. **Partial-Tile Prefill Tail (`GGML_RDNA3_PREFILL_TAIL=1`)** — `ggml/src/ggml-hip/rdna3/native.hpp`, `decode.hip`, `ggml/src/ggml-cuda/fattn.cu`:
   - Lowers `bulk_tile` minimum query count from `nq >= 128` down to **`nq >= 16`** (`n >= 4096`), using `splits = 32` for `nq < 43` and `splits = 16` for `nq >= 43` (also fixing the `1u << args.nq` logging bit shift for `nq >= 16`).
   - Eliminates the 2.5× slower stock `flash_attn_ext_f16` fallback on partial follow-up microbatches (`16..127` tokens), speeding up interactive follow-up prefills by **+2.3–2.8% at 64K** and **+9.0–13.7% at 128K** while lowering 128K peak VRAM by `300 MB`.

## Runtime Flags (Full Waves 1–7 Stack)

```sh
export GGML_RDNA3_DECODE=1 GGML_RDNA3_REUSE=3 GGML_RDNA3_SWIGLU=4 \
       GGML_RDNA3_MERGE=1 GGML_RDNA3_PREFILL=12 GGML_RDNA3_TUNED_PREFILL=1 \
       GGML_RDNA3_CONV_CONCAT=3 GGML_RDNA3_RMS_WAVE=1 GGML_RDNA3_SOFTPLUS_GATE=2 \
       GGML_RDNA3_SCORE=5 LLAMA_SHARE_RS_SLOTS=1
export GGML_RDNA3_ACT_CACHE=1 GGML_RDNA3_ADD_RMS=2 GGML_RDNA3_CONV_NORM=1 \
       GGML_RDNA3_GDN_AB=1 GGML_RDNA3_GLU_Q8=1 \
       GGML_RDNA3_GDN_OUT=1 GGML_RDNA3_ATTN_FUSE=1 GGML_RDNA3_ROWWAVE_EXT=1 \
       GGML_RDNA3_GDN_STATE=1 GGML_RDNA3_CONV_SUPER=1 GGML_RDNA3_QK_FUSE=1 \
       GGML_RDNA3_DECODE_ONCE=31 GGML_RDNA3_K_PANEL=1 GGML_RDNA3_PANEL_OPT=1
# Wave 7: use GGML_RDNA3_ATTN_V7=1 GGML_RDNA3_PREFILL_TAIL=1 (max speed)
#         or GGML_RDNA3_ATTN_V7=4 (strict 0-ULP bit-exact vs Wave 6)
export GGML_RDNA3_ATTN_V7=1 GGML_RDNA3_PREFILL_TAIL=1
```

## Files in This Directory
- [`wave7-over-wave6.patch`](wave7-over-wave6.patch) — Incremental Wave 7 diff over Wave 6 (`e533bea12..2be098450`)
- [`wave1-7-over-llm-hip-64.patch`](wave1-7-over-llm-hip-64.patch) — Complete cumulative Waves 1–7 diff over `llm-hip-64` (`7654245e8..2be098450`)
- [`wave7-results.json`](wave7-results.json) — Final verified 64K & 128K benchmark JSON
- [`bench_wave7_final.py`](bench_wave7_final.py), [`bench_wave7.py`](bench_wave7.py), [`verify_wave7.py`](verify_wave7.py) — Benchmark & 128-token logprob verification scripts
