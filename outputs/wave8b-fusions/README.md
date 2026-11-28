# Wave 8B: 57/64 Mixed SwiGLU Dispatch, Vectorized `act_panel::dot_v8` (`k=5120`) & Non-Temporal `tps=20` Decode Attention (gfx1100)

Wave 8B follows up directly on the post-Wave-8A live GPU profile (`43.43 ms/cycle` @ 64K, `49.86 ms/cycle` @ 128K), resolving the top 3 remaining decode bottlenecks identified on the AMD Radeon RX 7900 XT (`gfx1100`, ROCm/HIP 7.2.4) running `Qwen3.8-27B-UD-IQ4_XS.gguf` + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`K=q5_0`, `V=q4_0`, HIP Graphs ON).

All Wave 8B optimizations have **0 VGPR scratch spills** and **-0.01 GiB peak VRAM** at 128K (`18.67 GiB`).

## Kernels & Fixes Implemented

1. **Unblock all 18 Mixed FFN SwiGLU Layers (`ggml-cuda.cu`)**
   - In Wave 8A, `ggml_cuda_can_fuse` rejected mixed quant types before reaching `ggml_cuda_gfx1100_swiglu`, leaving only the 39 uniform FFN layers fused. Adding a dedicated `GGML_OP_MUL_MAT + GGML_OP_MUL_MAT + GGML_OP_GLU` dispatch check immediately activates all 18 mixed pairs (`9× (IQ3_S, IQ4_XS)`, `3× (IQ4_XS, IQ3_S)`, `4× (IQ3_XXS, IQ3_S)`, `2× (IQ4_XS, Q4_K)`), bringing fused SwiGLU coverage to **57 / 64 FFN layers** (`0-ULP bit-exact`).
2. **`GGML_RDNA3_PANEL_OPT=2` — Vectorized `act_panel::dot_v8` for `k = 5120` (`panel.cuh`)**
   - Upgrades the remaining 129 `IQ4_XS` MatVec calls/cycle with `k < 10240` (`10240×5120`, `5120×5120`, etc. — previously on Wave-1 narrow 7-load `dot<5>`) to `b64` header + `b128` `qs` loads (`waves=8`, `__mul24`, `0-ULP bit-exact`).
3. **`GGML_RDNA3_ATTN_V7=5` — Non-Temporal K/V Loads + Wave-Quantized `tps=20` (`decode-v7.cuh`, `decode.hip`, `native.hpp`)**
   - Uses `__builtin_nontemporal_load` for 2.48 GB KV cache reads (bypassing the 80 MB L3) and sets `rdna_tiles_per_split = 20` (`190` splits @ 121K = `760` WGs ≈ `6 × 126` resident WGs, eliminating the half-empty tail wave and cutting `split_merge` & scratch buffer size by 20%).
   - Cold-HBM isolated (`620 MB` rotating, `108 VGPRs`, `0 spills`, `12 waves/SIMD`): **`501.3 → 485.3 µs` (-3.2%, 319.5 GB/s = 42.2% HBM)** at `n = 121,150` and **`256.2 → 251.3 µs` (-1.9%)** at `n = 58,150`.

## Numerical Verification (10K Prefix + 814-tok Follow-up + 128-tok Greedy Decode)

| Config vs Wave 7 Fast | Exact Tokens | `max\|Δlogprob\|` | Content Match |
|---|---:|---:|---|
| `SWIGLU_EXT=1` (57/64 mixed+uniform) + `IQ3_PANEL=1` | **128 / 128** | **`0.000000`** | **BIT-EXACT** |
| `+ PANEL_OPT=2` (`wave8b_exact`) | **128 / 128** | **`0.000000`** | **BIT-EXACT** |
| All 9 × 384-tok benchmarks (`10K`, `64K`, `128K`) for `wave8b_exact` | **9 / 9 SHAs** | **`0.000000`** | **100% IDENTICAL SHA-256** |

## End-to-End Serving Benchmarks (`n_predict=384`, HIP Graphs ON, `ROCm0`)

| Context | Workload | Wave 7 Fast | Wave 8A Exact | **Wave 8B Exact (0-ULP, 9/9 SHAs)** | Wave 8A Full | **Wave 8B Full (`+ ATTN_V7=5 + GDN_SCAN`)** |
|---|---|---:|---:|---:|---:|---:|
| **10K** (`9,907` tok) | Cold Coding #1 (`274/433`) | `94.49` | `95.92` | **`96.32`** (+1.94%) | `90.48` | `88.31` (263/478) |
| **10K** | Exact Copy (`304/316`) | `129.87` | `131.30` | **`131.46`** (+1.22%) | `131.10` | **`132.66`** (304/313) |
| **10K** | Tail Coding #2 (`265/464`) | `87.76` | `88.49` | **`89.17`** (+1.61%) | `92.73` | `88.24` (263/472) |
| **64K** (`56,050` tok) | Cold Coding #1 (`268/457`) | `81.70` | `82.41` | **`82.93`** (+1.51%) | `87.46` | `87.05` (273/440) |
| **64K** | Exact Copy (`282/399`) | `92.74` | `93.72` | **`94.31`** (+1.69%) | `116.54` | **`117.62`** (302/323) |
| **64K** | **Tail Coding #2 (`267/460`, identical SHA)** | `80.58` | `81.75` | **`82.30`** (+2.13%) | `80.65` | **`82.80`** (**+2.76%**, identical SHA) |
| **128K** (`123,324` tok) | Cold Coding #1 (`274/426`) | `75.84` | `76.70` | **`77.20`** (+1.79%) | `77.91` | `75.70` (271/446) |
| **128K** | **Exact Copy (`306/306`, identical SHA `3db62528ba860836`)** | `106.52` | `107.81` | **`108.41`** (+1.77%) | `108.41` | **`109.37`** (**+2.68%**, **2.18×** Stock HIP, **1.90×** Stock Vulkan) |
| **128K** | Tail Coding #2 (`260/489`) | `66.92` | `67.81` | **`68.06`** (+1.70%) | `70.83` | **`71.17`** (264/470) |
| **128K** | **Peak VRAM** | `18.68 GiB` | `18.68 GiB` | **`18.68 GiB`** | `18.68 GiB` | **`18.67 GiB`** (-0.01 GiB) |

## Recommended Environment Flags (Wave 8B)

```sh
# 0-ULP bit-exact mode (on top of Wave 7):
export GGML_RDNA3_IQ3_PANEL=1
export GGML_RDNA3_SWIGLU_EXT=1
export GGML_RDNA3_PANEL_OPT=2

# Full fastest mode (adds NT+tps=20 attention + Wave32 NT GDN scan):
export GGML_RDNA3_ATTN_V7=5
export GGML_RDNA3_GDN_SCAN=1
```

## Files
- [wave8b-over-wave8a.patch](wave8b-over-wave8a.patch) — incremental Wave 8B patch over Wave 8A
- [wave1-8b-over-llm-hip-64.patch](wave1-8b-over-llm-hip-64.patch) — full cumulative Waves 1–8B patch over `llm-hip-64`
- [wave8b-results.json](wave8b-results.json) · [profile_wave8a_summary.json](profile_wave8a_summary.json) — benchmark & GPU profile JSONs
- [verify_wave8b.py](verify_wave8b.py) · [bench_wave8b.py](bench_wave8b.py) · [bench_attn_v8b.hip](bench_attn_v8b.hip)
