# Qwen4-35B-A3B (`UD-Q3_K_XL`) on RX 7900 XT (ROCm / HIP)

Target: `/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf`
Source: `/home/marco/Projects/llama.cpp-rocm` (branch `rdna3-qwen4-opt`, based on upstream `59b7165` / `b12973`)
Hardware: Radeon RX 7900 XT (`gfx1100`, 20 GiB VRAM), Ryzen 7 5700X, 31 GiB RAM, `extra/hip-runtime-amd 10.1-2`
KV cache: `-ctk q5_0 -ctv q4_0 -fa 1` (native `q5_0-q4_0` FlashAttention compiled via `GGML_CUDA_FA_QUANTS`)

## Optimization Progression (`llama-bench -ngl 99 -fa 1 -ctk q5_0 -ctv q4_0 -r 3`)

| Wave | Change | `pp512 @ d=0` | `tg64 @ d=0` | `pp512 @ d=16384` | `tg64 @ d=16384` | MTP 32k (`llama-cli`, temp 0) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Wave 0** | Upstream `59b7165` + `q5_0-q4_0` FA | `1965.95 t/s` | `65.97 t/s` | `2018.85 t/s` | `59.25 t/s` | `92.6 t/s` |
| **Wave 1** | `rdna3_act_cache` (`q8_1` cache for `MUL_MAT` + `MUL_MAT_ID`) | `3148.06 t/s` | `69.98 t/s` (+6.1%) | `2522.96 t/s` | `62.38 t/s` (+5.3%) | `97.9 t/s` (+5.7%) |
| **Wave 2** | `MMVQ_PARAMETERS_RDNA3_0` `Q8_0` `small_k` (`rows_per_block = nwarps`) | `3151.14 t/s` | `74.51 t/s` (+12.9% vs W0) | `2514.98 t/s` | `65.92 t/s` (+11.3% vs W0) | `98.1 t/s` (+5.9%) |
| **Wave 3** | 3-op `{SIGMOID, SCALE, DSV4_HC_POST}` fusion + MTP `ncols_dst=2..4` tune | `3136.89 t/s` | `77.06 t/s` (+16.8% vs W0) | `2497.06 t/s` | `67.77 t/s` (+14.4% vs W0) | `89.9 t/s` *(MTP `ncols_dst=2..4` regressed vs W2)* |
| **Wave 4** | Revert `ncols_dst=2..4`, `hc_pre` Wave32 `q8_1` fusion, MoE `nwarps` test | `3094.41 t/s` | `76.89 t/s` (+16.6% vs W0) | `2460.71 t/s` | `67.83 t/s` (+14.5% vs W0) | **`101.6 t/s`** (+9.7% vs W0) |
| **Wave 5** | Revert MoE `nwarps`, `Q8_SMALL_K=4`, `rdna3_hc_rms_norm_mul_q8_2048` | **`3156.70 t/s`** | `75.95 t/s` (+15.1% vs W0) | `2003.20 t/s` | `64.61 t/s` (+9.0% vs W0) | `100.8 t/s` (+8.9% vs W0) |
| **Wave 5b (Final)** | Fix `RMS_NORM+MUL` cache invalidation + restore `Q8_SMALL_K=2` | `2011.18 t/s` | `76.67 t/s` (+16.2% vs W0) | `1987.25 t/s` | `67.86 t/s` (+14.5% vs W0) | `94.3 t/s` *(64k `llama-cli`: **`76.1 t/s`**)* |
| **Wave 6** | `rdna3_silu_q8_256`, `rdna3_silu_mul_q8_512`, `sigmoid_mul_add_f32` | `1973.23 t/s` | **`77.77 t/s`** (+17.9% vs W0) | `1882.85 t/s` | **`68.66 t/s`** (+15.9% vs W0) | `95.9 t/s` *(64k `llama-cli`: `74.8 t/s`)* |

## Notes
- `64k` context (`-c 65536 -ctk q5_0 -ctv q4_0 -fa on --lazy-mode auto -fit off`) in `llama-cli` improved from `62.6 t/s` (initial) to **`74.8–76.1 t/s`**, using `18,607 MiB` on `ROCm0` (`1,424 MiB` free).
- `roctracer` pure decode (`tg32 @ d=0`, excluding 723 ms model upload):
  - Wave 0: `414.54 ms` (`12.56 ms/tok`, `2,382` launches/tok, `quantize_q8_1`: `14,949` calls / `27.58 ms`)
  - Wave 5b: `360.33 ms` (`10.92 ms/tok`, `2,061` launches/tok, `quantize_q8_1`: `6,666` calls / `12.56 ms`)
  - Wave 6: **`359.83 ms`** (**`10.90 ms/tok`**, **`1,980` launches/tok**, `quantize_q8_1`: **`3,993` calls / `7.85 ms`** — **`-73.3%` `quantize_q8_1` calls**, **`-402` launches/tok**).
- `roctracer` pure decode compute (`tg32 @ d=0`, excluding 723 ms model upload):
  - Wave 0: `414.54 ms` (`12.56 ms/tok`, `2,382` launches/tok)
  - Wave 1: `410.16 ms` (`12.43 ms/tok`, `quantize_q8_1` 14,949 -> 11,979 calls)
  - Wave 2: `380.32 ms` (`11.52 ms/tok`, `Q8_0` `mmvq` 155.09 ms -> 123.68 ms)
  - Wave 3: `370.84 ms` (`11.24 ms/tok`, `2,222` launches/tok via `dsv4_hc_post_f32<false, true>`)
  - Wave 4: `375.16 ms` (`11.37 ms/tok`, `2,142` launches/tok via `dsv4_hc_pre_f32<true, true>`, `quantize_q8_1` 11,979 -> 9,339 calls; `Q4_K/IQ3_S/IQ4_XS` `nwarps` bump added `+6.88 ms` to revert in W5)
- 64k context (`-c 65536 -ctk q5_0 -ctv q4_0 -fa on --lazy-mode auto -fit off`) uses `18,607 MiB` on `ROCm0` (`1,424 MiB` free).
