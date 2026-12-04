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

## `UD-IQ3_S` Results (Wave 6 `1f93e64`, `-ctk q5_0 -ctv q4_0 -fa 1`)

Target: `/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf` (`27.75 GiB`)

| Metric | Value | Notes |
|---|---:|---|
| `llama-bench` `pp512 @ d=0` | `2200.59 ± 74.86 t/s` | +11.5% vs `UD-Q3_K_XL` |
| `llama-bench` `tg64 @ d=0` | **`84.74–85.00 t/s`** | +9.3% vs `UD-Q3_K_XL` (`77.77 t/s`) |
| `llama-bench` `pp512 @ d=16384` | `1872.22 ± 9.66 t/s` | — |
| `llama-bench` `tg64 @ d=16384` | **`74.26–74.50 t/s`** | +8.5% vs `UD-Q3_K_XL` (`68.66 t/s`) |
| `llama-cli` `64K` (no MTP) | **`82.4 t/s`** | `17,524 MiB` self (`2,496 MiB` free on `ROCm0`) |
| `llama-cli` `64K` + **MTP** (reasoning) | **`95.1–97.9 t/s`** | `36.7%` accept (`66/180`), len `2.10`, **`1,514 MiB` free** |
| `llama-cli` `64K` + **MTP** (C++20 coding) | **`110.2 t/s`** | `49.8%` accept (`114/229`), len `2.48` |
| `roctracer` `tg32 @ d=0` | **`280.34 ms` (`8.49 ms/tok`)** | HIP Graphs captured 31/33 steps (`8.07 ms/tok` graphed) |

### Wave 7 Rejected Experiments (`UD-IQ3_S`, all reverted)
- `Q6_K`/`Q5_K`/`Q4_K` `small_k` (`rows_per_block=4`): regressed (`81.59–81.71 t/s` `d=0`, `72.18–72.36` `d=16384`) due to `QK_K=256` register pressure lowering occupancy.
- `rdna3_rowwave_project` (`4w×2r`, `cols=1..4`): flat (`85.08` `d=0`, `74.58` `d=16384`, `97.3` `64K+MTP`), still re-decodes weights per column.
- `rdna_decode_once` (`Q4_K`/`Q5_K`/`Q6_K`): regressed slightly (`84.05` `d=0`, `73.57` `d=16384`, `95.5` `64K+MTP`) on `k=2048` (`8` super-blocks).
- `fattn-vec` `nthreads_KQ_q = 8 / 32`: `32` improved `d=16384` (`75.53 t/s`) & `d=32768` (`67.69 t/s`), but dropped `d=0` to `71.90 t/s`; conditional `ne11 >= 2048` also hit `d=0` (`81.00 t/s`) because `K->ne[1]` is full allocated KV size.
- `rdna3_sigmoid_mul_q8`: regressed (`81.53` `d=0`, `93.0` `64K+MTP`) and diverged on greedy `--temp 0` due to non-contiguous 3D tensor strides.

### Hardware Tuning Sweep (`UD-IQ3_S`, `-60 mV` undervolt, `1f93e64`)

| MCLK / PPT | `pp512 @ d=0` | `tg64 @ d=0` | `pp512 @ d=16384` | `tg64 @ d=16384` | `64K+MTP` Reasoning | `64K+MTP` C++20 Coding |
|---|---:|---:|---:|---:|---:|---:|
| `1249 MHz` / `253 W` | `2,200.59 t/s` | `85.00 t/s` | `1,872.22 t/s` | `74.50 t/s` | `95.1–97.9 t/s` | `110.2 t/s` |
| `1300 MHz` / `253 W` | `1,911.38 t/s` | `82.03 t/s` | `1,807.21 t/s` | `72.17 t/s` | **`98.9 t/s`** | `117.0 t/s` |
| `1300 MHz` / `260 W` | `3,044.91 t/s` | `85.91 t/s` | `2,451.67 t/s` | `74.92 t/s` | `98.8 t/s` | `117.2 t/s` |
| `1300 MHz` / `282 W` | **`3,051.13 t/s`** | `85.99 t/s` | `2,453.03 t/s` | `74.91 t/s` | `98.6 t/s` | `117.2 t/s` |
| **`1325 MHz` / `282 W`** | `3,047.97 t/s` | **`86.56 t/s`** | **`2,459.59 t/s`** | **`75.38 t/s`** | **`99.6 t/s`** | **`117.7 t/s`** |

- **`260 W` sweet spot:** `253 W` throttled `SCLK` when MCLK was raised to `1300 MHz`; `260 W` unlocked 100% of `282 W` performance with lower heat/power.
- **`-ot token_embd.weight=ROCm0`:** Tested at `1300 MHz / 253 W` (`98.8` vs `98.9 t/s`) — neutral, so keeping `token_embd.weight` (`333 MiB`) on CPU/Host preserves VRAM headroom.

## Long-Context Waves 1–3 (`UD-IQ3_S`, `1325 MHz` MCLK / `282 W`, `-60 mV`)

Commits on `rdna3-qwen4-opt` (over `1f93e64`):
- **LC Wave 1 (`10ac228`, `fattn-vec.cuh`):** Warp-level empty sparse-mask tile skip (`isfinite(maskh)` + `!any_nz` `V_row` skip) guarded by `k_VKQ_max > 2048`. Cuts `128K` `flash_attn_ext_vec` **15.8×** (`1,036.10 µs/call` -> `65.66 µs/call`).
- **LC Wave 2 (`4734a75`, `fattn.cu`):** Enable `amd_wmma_available(cc)` for sparse `flash_attn_ext_f16` prefill on RDNA3, with `ncols1 * ncols2 < 16 || Q->ne[0] > 256` guard so `Q->ne[1] <= 4` falls back cleanly without hitting `NO_DEVICE_CODE`. Cuts `128K` `flash_attn_ext_f16` **5.4×** (`16.51 ms/call` -> `3.08 ms/call`).
- **LC Wave 3 (`91b50ae`, `fattn.cu`):** Route small-batch (`Q->ne[1] <= 8`) sparse quantized KV attention (`K->ne[1] > 2048`, e.g. MTP speculative verification) to `fattn-vec` instead of dequantizing the full KV cache to F16 for dense MMA.

### Populated Context Sweep (`llama-bench -ngl 99 -fa 1 -ctk q5_0 -ctv q4_0 -p 512 -n 64 -r 3`)

| Populated Context | `pp512` (`1f93e64`) | `pp512` (**`91b50ae`**) | `pp512` Delta | `tg64` (`1f93e64`) | `tg64` (**`91b50ae`**) | `tg64` Delta |
|---|---:|---:|---:|---:|---:|---:|
| `d=4096` (4K) | `1,897.61 ± 19.37 t/s` | **`1,874.23 ± 22.43 t/s`** | `-1.2%` | `78.20 ± 0.65 t/s` | **`78.79 ± 0.57 t/s`** | `+0.8%` |
| `d=16384` (16K) | `1,723.60 ± 9.03 t/s` | **`1,848.95 ± 5.85 t/s`** | `+7.3%` | `72.03 ± 0.69 t/s` | **`77.01 ± 1.02 t/s`** | `+6.9%` |
| `d=32768` (32K) | `1,527.99 ± 9.12 t/s` | **`1,882.99 ± 5.54 t/s`** | `+23.2%` | `64.72 ± 0.52 t/s` | **`76.28 ± 0.78 t/s`** | `+17.9%` |
| `d=58150` (64K) | `1,207.10 ± 4.78 t/s` | **`1,906.24 ± 10.94 t/s`** | **`+57.9%`** | `56.22 ± 0.19 t/s` | **`75.50 ± 0.70 t/s`** | **`+34.3%`** |
| `d=121150` (128K) | `799.45 ± 5.98 t/s` | **`1,745.26 ± 28.31 t/s`** | **`+118.3% (2.18×)`** | `41.29 ± 0.10 t/s` | **`72.29 ± 0.72 t/s`** | **`+75.1%`** *(91.7% vs 4K)* |

### Populated 57K (`-c 65536`) & Short-Context `64K + MTP` (`llama-cli --temp 0`)

- **57K prompt + MTP (`--spec-type draft-mtp`):** `70.7 t/s` (LC Wave 2 `4734a75`, `Prompt: 2,560.5 t/s`) -> **`80.4 t/s`** (LC Wave 3 `91b50ae`, `Prompt: 2,562.8 t/s`, **+13.7%**; plain decode `--spec-type none`: `75.0 t/s`, `Prompt: 2,773.2 t/s`).
- **Short-context `64K + MTP` (`91b50ae`):** Reasoning (`-n 128`): **`101.9 t/s`**; C++20 coding (`-n 192`): **`98.5 t/s`**.
- **`128K` VRAM (`-c 131072 -ctk q5_0 -ctv q4_0 -fa on --lazy-mode auto -fit off`):** `18,292 MiB` self (**`1,728 MiB` free**) without MTP; `18,763 MiB` self (**`504 MiB` free**) with MTP.
