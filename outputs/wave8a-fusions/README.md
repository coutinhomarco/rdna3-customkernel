# Wave 8A: Fast `IQ3_S` LDS+Panel, Upgraded/Mixed Fused SwiGLU (57/64 FFN Layers) & Coalesced Wave32 GDN Scan (gfx1100)

Wave 8A targets the three highest-ROI non-attention decode bottlenecks remaining after Wave 7 on the AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs / 42 WGPs, 20 GiB GDDR6, 80 MB L3 Infinity Cache, `756.9 GB/s` shader read ceiling, ROCm/HIP 7.2.4, CachyOS) running `Qwen3.8-27B-UD-IQ4_XS.gguf` + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`K=q5_0`, `V=q4_0`, HIP Graphs ON).

All Wave 8A optimizations are opt-in via environment flags, have **0 VGPR scratch spills**, and use **0.00 GiB extra VRAM** (`18.68 GiB` peak at `-c 131072 -ub 256`).

## Kernels Implemented

1. **`GGML_RDNA3_IQ3_PANEL=1` — 2 KB LDS `iq3s_grid` + Branchless `neg4_nonzero` + Coalesced `act_panel` (`decode-once.cuh`, `mmvq.cu`, `ggml-cuda.cu`)**
   - Stages the 512-entry `iq3s_grid` (2 KB) in LDS and replaces emulated `__vcmpne4`/`__vsub4` with a 4-instruction branchless exact two's-complement negation (`ones = __mul24(m4, 0x00204081) & 0x01010101u; mask = (ones << 8) - ones; (gp ^ mask) + ones`, mathematically exact with zero inter-byte carry because every byte in `iq3s_grid` and `iq3xxs_grid` is in `[1..62]`, zero `0x00` bytes).
   - Routes `IQ3_S` (`k % 1024 == 0`, `cols = 4 | 5`) onto the existing coalesced `act_panel` cache (`rdna3_cache` kind=1, `w8, r1`, `90 VGPRs`, `0 spills`, `16 waves/SIMD`) and adds `IQ3_S` to all 5 upstream inline `emit_panel` producers (`add-rms`, `gdn-out`, `attn-fuse`, `glu-q8`, `GGML_OP_GLU`).
   - Cold-HBM isolated (`342 MB` rotating): **`89.3 → 60.7 µs` (-32.0%, 630.6 GB/s = 83.3% HBM)** on `17408×5120` and **`82.6 → 63.2 µs` (-23.5%, 605.9 GB/s = 80.0% HBM)** on `5120×17408`. **0-ULP bit-exact.**

2. **`GGML_RDNA3_SWIGLU_EXT=1` — Upgraded `IQ4_XS` + Mixed/Uniform Split-Wave Fused SwiGLU (`swiglu.cuh`)**
   - Upgrades the 31 `('IQ4_XS', 'IQ4_XS')` FFN layers from narrow scalar loads to `b64` header + `b128` `qs` loads in `split, waves=8` (`94 VGPRs`, `0 spills`, `16 waves/SIMD`, **`673.5 GB/s = 89.0% HBM`**, **-27.0%** vs joint narrow baseline on cold HBM).
   - Extends split-wave fused SwiGLU (even waves compute `gate`, odd waves compute `up`, meeting in `__shared__ float gates[4][cols]`) to cover **57 / 64 FFN layers**:
     - `act_panel`-shared pairs: `('IQ4_XS', 'IQ4_XS')` (31), `('IQ3_S', 'IQ4_XS')` (9), `('IQ4_XS', 'IQ3_S')` (3), `('IQ3_XXS', 'IQ3_S')` (4), `('IQ3_S', 'IQ3_S')` (2), `('IQ3_XXS', 'IQ3_XXS')` (2) — with `('IQ3_S', 'IQ4_XS')` reaching **`132.7 µs` (645.3 GB/s = 85.3% HBM)** on cold HBM (`94 VGPRs`, `0 spills`, `16 waves/SIMD`).
     - `Q8KPanel32`-shared pairs: `('Q5_K', 'Q5_K')` (4), `('Q4_K', 'Q4_K')`, and mixed `('IQ4_XS', 'Q4_K')` (2, even waves read `act_panel`, odd waves read `Q8KPanel32`).
   - **0-ULP bit-exact** across all 57 layers.

3. **`GGML_RDNA3_GDN_SCAN=1` — Full-Wave32 Coalesced `float4` + Non-Temporal GDN Decode Scan (`gated_delta_net.cu`)**
   - Replaces stock strided 4-byte scalar state reads/writes (`16 × b32` per lane) with full-Wave32 512-byte coalesced `float4` bursts (`32 lanes × float4` = 1 full `S_v=128` column per wave, `cols_per_wave=4`, `num_warps=8`, `52 VGPRs`, `0 spills`, `16 waves/SIMD`, `0 B` LDS) using non-temporal state loads/stores (`__builtin_nontemporal_load` / `__builtin_nontemporal_store`) for decode steps (`n_tokens <= 16`, leaving prefill untouched).
   - Cold-HBM isolated (`48 layers × 3.15 MB in + 5 × 3.15 MB out = 906 MB`): **`47.48 → 28.42 µs/layer` (-40.1%, `2.28 → 1.36 ms / 48 layers`, 665 GB/s)**. Per-layer accuracy vs stock: `dst_maxd = 1.79e-07`, `st_maxd = 1.91e-06` (`~1 ULP` FP32).

## Numerical Verification (10K Prefix + 814-tok Follow-up + 128-tok Greedy Decode)

| Config vs Wave 7 Fast | Exact Tokens | `max\|Δlogprob\|` | Content Match |
|---|---:|---:|---|
| `GGML_RDNA3_IQ3_PANEL=1` | **128 / 128** | **`0.000000`** | **BIT-EXACT** |
| `GGML_RDNA3_SWIGLU_EXT=1` | **128 / 128** | **`0.000000`** | **BIT-EXACT** |
| `IQ3_PANEL=1 + SWIGLU_EXT=1` (`wave8a_exact`) | **128 / 128** | **`0.000000`** | **BIT-EXACT** |
| All 9 × 384-tok benchmarks (`10K`, `64K`, `128K`) for `wave8a_exact` | **9 / 9 SHAs** | **`0.000000`** | **100% IDENTICAL SHA-256** |

## End-to-End Serving Benchmarks (`n_predict=384`, HIP Graphs ON, `ROCm0`)

| Context | Workload | Wave 7 Fast | Wave 8A Exact (`IQ3_PANEL + SWIGLU_EXT`, 0-ULP) | Wave 8A Full (`+ GDN_SCAN`) |
|---|---|---:|---:|---:|
| **10K** (`9,907` tok, `-c 65536 -ub 512`) | Cold Coding #1 (`274/433`) | `94.49 tok/s` | **`95.92 tok/s`** (+1.51%, identical SHA) | `90.48 tok/s` (266/464) |
| **10K** | Exact Copy (`304/316`) | `129.87 tok/s` | **`131.30 tok/s`** (+1.10%, identical SHA) | `131.10 tok/s` (303/320) |
| **10K** | Tail Coding #2 (`265/464`) | `87.76 tok/s` | **`88.49 tok/s`** (+0.83%, identical SHA) | `92.73 tok/s` (269/456) |
| **64K** (`56,050` tok, `-c 65536 -ub 512`) | Cold Coding #1 (`268/457`) | `81.70 tok/s` | **`82.41 tok/s`** (+0.87%, identical SHA) | `87.46 tok/s` (274/436) |
| **64K** | Exact Copy (`282/399`) | `92.74 tok/s` | **`93.72 tok/s`** (+1.06%, identical SHA) | `116.54 tok/s` (302/322) |
| **64K** | Tail Coding #2 (`267/460`) | `80.58 tok/s` | **`81.75 tok/s`** (+1.45%, identical SHA) | `80.65 tok/s` (265/471) |
| **128K** (`123,324` tok, `-c 131072 -ub 256`) | Cold Coding #1 (`274/426`) | `75.84 tok/s` | **`76.70 tok/s`** (+1.13%, identical SHA) | **`77.91 tok/s`** (275/431) |
| **128K** | **Exact Copy (`306/306`, identical SHA `3db62528ba860836`)** | `106.52 tok/s` | **`107.81 tok/s`** (+1.21%, identical SHA) | **`108.41 tok/s`** (**+1.77%**, identical SHA) |
| **128K** | Tail Coding #2 (`260/489`) | `66.92 tok/s` | **`67.81 tok/s`** (+1.33%, identical SHA) | **`70.83 tok/s`** (265/472) |
| **128K** | **Peak VRAM** | `18.68 GiB` | **`18.68 GiB`** (+0.00 GiB) | **`18.68 GiB`** (+0.00 GiB) |

### Cumulative Progress at 128K (`123,324` prompt tokens, `-c 131072 -ub 256`)

| Build | Exact Copy (`306/306`, SHA `3db62528ba860836`) | Coding #1 | Peak VRAM |
|---|---:|---:|---:|
| Pure Stock Upstream HIP (`e6d624b9a`) | `50.22 tok/s` (1.00×) | `33.78 tok/s` (1.00×) | `18.92 GiB` |
| Pure Stock Upstream Vulkan (`e6d624b9a`) | `57.60 tok/s` (1.15×) | `44.44 tok/s` (1.32×) | — |
| Prior Repo Best (`shared-slots`, Nov 26) | `89.76 tok/s` (1.79×) | `63.21 tok/s` (1.87×) | `18.92 GiB` |
| Wave 6 (`DECODE_ONCE + K_PANEL + PANEL_OPT`) | `98.48 tok/s` (1.96×) | `70.14 tok/s` (2.08×) | `18.97 GiB` |
| Wave 7 Fast (`ATTN_V7=1 + PREFILL_TAIL=1`) | `106.52 tok/s` (2.12×) | `75.84 tok/s` (2.25×) | `18.68 GiB` |
| **Wave 8A Exact (`+ IQ3_PANEL=1 + SWIGLU_EXT=1`, 0-ULP)** | **`107.81 tok/s` (2.15×)** | **`76.70 tok/s` (2.27×)** | **`18.68 GiB`** |
| **Wave 8A Full (`+ GDN_SCAN=1`)** | **`108.41 tok/s` (2.16×)** | **`77.91 tok/s` (2.31×)** | **`18.68 GiB`** |

## Recommended Environment Flags

Add on top of Wave 7 flags:
```sh
export GGML_RDNA3_IQ3_PANEL=1     # 0-ULP exact: 2KB LDS iq3s_grid + branchless neg4 + act_panel
export GGML_RDNA3_SWIGLU_EXT=1    # 0-ULP exact: upgraded IQ4_XS + 57/64 mixed/uniform split-wave SwiGLU
export GGML_RDNA3_GDN_SCAN=1      # Optional (~1 ULP FP32): Wave32 coalesced float4 + NT GDN decode scan
```

## Files
- [wave8a-over-wave7.patch](wave8a-over-wave7.patch) — incremental patch over Wave 7
- [wave1-8a-over-llm-hip-64.patch](wave1-8a-over-llm-hip-64.patch) — full cumulative Waves 1–8A patch over `llm-hip-64`
- [wave8a-results.json](wave8a-results.json) — full 10K / 64K / 128K benchmark results with SHA-256 hashes & VRAM
- [verify_wave8a.py](verify_wave8a.py) · [bench_wave8a.py](bench_wave8a.py) — verification and benchmark harnesses
- [bench_iq3_panel.hip](bench_iq3_panel.hip) · [bench_swiglu.hip](bench_swiglu.hip) · [bench_gdn_micro.hip](bench_gdn_micro.hip) — standalone cold-HBM microbenchmarks
