# Qwen4-35B-A3B (RDNA3 `gfx1100` — Waves 1–6 + Long-Context Waves 1–3)

Custom HIP / RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT, 84 CUs, Wave32, 20 GiB VRAM) kernel optimizations and op-chain fusions for **Qwen4-35B-A3B** (`qwen4exp`) with `q5_0`/`q4_0` KV cache FlashAttention and optional **MTP** (`--spec-type draft-mtp`) speculative decoding.

- **Target model:** `Qwen4-35B-A3B-UD-Q3_K_XL.gguf` (`qwen4exp`, 40 layers, 256 experts / 8 active + shared expert, `d_model=2048`, `mHC` 4-stream hyper-connections, GQA with `q5_0`/`q4_0` FlashAttention)
- **Upstream base:** `ggml-org/llama.cpp` `59b7165` (`b12973`)
- **Patch:** [`waves1-9-over-59b7165.patch`](waves1-9-over-59b7165.patch) *(also [`waves1-6-over-59b7165.patch`](waves1-6-over-59b7165.patch))*

## Headline Results (`UD-Q3_K_XL`, `-fa 1 -ctk q5_0 -ctv q4_0`)

| Metric | Wave 0 (Upstream `59b7165`) | **Waves 1–6 (`1f93e64`)** | Delta |
|---|---:|---:|---:|
| `llama-bench` `tg64 @ d=0` | 65.97 t/s | **77.77 ± 0.82 t/s** | **+17.9%** |
| `llama-bench` `tg64 @ d=16384` | 59.25 t/s | **68.66 ± 0.32 t/s** | **+15.9%** |
| `llama-cli` `64k` ctx (`-c 65536`) | 62.6 t/s | **74.8–76.1 t/s** *(18,607 MiB VRAM)* | **+19.5–21.6%** |
| `llama-cli` `32k` + MTP (`--spec-type draft-mtp`) | 92.6 t/s | **95.9–101.6 t/s** | **+3.6–9.7%** |
| **`UD-IQ3_S`** `tg64 @ d=0` / `d=16384` | — | **85.00 t/s** / **74.50 t/s** | **+9.3% / +8.5% vs `UD-Q3_K_XL`** |
| **`UD-IQ3_S`** `64K` + MTP (`-c 65536`) | — | **95.1–97.9 t/s** *(coding **110.2 t/s**)* | **Fits 64K + MTP** (`1,514 MiB` free) |
| **`UD-IQ3_S`** (`1325 MHz` MCLK, `282 W`, `-60 mV`) | — | **86.56 t/s** `d=0` / **75.38 t/s** `d=16384` | **`3,048` `pp512`, `99.6` / `117.7 t/s` `64K+MTP`** |
| **`UD-IQ3_S`** `64K` (`d=58150`, `91b50ae`) | `1,207.10` `pp` / `56.22` `tg` (`1f93e64`) | **`1,906.24` `pp` / `75.50` `tg`** | **`+57.9%` prefill / `+34.3%` decode** |
| **`UD-IQ3_S`** `128K` (`d=121150`, `91b50ae`) | `799.45` `pp` / `41.29` `tg` (`1f93e64`) | **`1,745.26` `pp` / `72.29` `tg`** | **`2.18×` prefill / `+75.1%` decode (`91.7%` vs 4K)** |
| **`UD-IQ3_S`** `57K` populated + MTP (`91b50ae`) | `70.7 t/s` (`4734a75`) | **`80.4 t/s`** (`Prompt: 2,562.8 t/s`) | **`+13.7%` vs LC W2** *(plain `75.0 t/s`)* |
| `roctracer` pure decode `tg32` | 414.54 ms (2,382 launches/tok) | **359.83 ms** (1,980 launches/tok) | **-402 launches/tok** |
| `roctracer` `quantize_q8_1` calls (`tg32`) | 14,949 calls (27.58 ms) | **3,993 calls (7.85 ms)** | **-73.3% calls** |

## Summary of Waves 1–6

| Wave | Key Changes | Env Flag / Default |
|---|---|---|
| Wave 1 | `rdna3_act_cache`: `q8_1` activation cache for `MUL_MAT` + `MUL_MAT_ID` (`ne11 = 1..8`) | *(enabled on `gfx1100`)* |
| Wave 2 | `MMVQ_PARAMETERS_RDNA3_0` `Q8_0` `small_k` (`rows_per_block = nwarps`) | `GGML_RDNA3_Q8_SMALL_K=2` *(default)* |
| Wave 3 | 3-op `{SIGMOID, SCALE, DSV4_HC_POST}` fusion (`dsv4_hc_post_f32<false, true>`) | *(enabled on `gfx1100`)* |
| Wave 4 | `dsv4_hc_pre_f32<true, true>` Wave32 `q8_1` fusion; reverted MTP `ncols_dst=2..4` regression | *(enabled on `gfx1100`)* |
| Wave 5 / 5b | `rdna3_hc_rms_norm_mul_q8_2048` + fixed `RMS_NORM+MUL` in-place cache invalidation; restored `Q8_SMALL_K=2` | *(enabled on `gfx1100`)* |
| Wave 6 | `rdna3_silu_q8_256`, `rdna3_silu_mul_q8_512`, and `sigmoid_mul_add_f32` (`{SIGMOID, MUL, ADD}` shared-expert tail fusion) | *(enabled on `gfx1100`)* |
| LC Wave 1 | `fattn-vec.cuh`: warp-level empty sparse-mask tile skip (`k_VKQ_max > 2048`) | *(enabled on HIP)* |
| LC Wave 2 | `fattn.cu`: enable `amd_wmma_available(cc)` sparse `flash_attn_ext_f16` prefill (`ncols1*ncols2 >= 16`) | *(enabled on `gfx1100`)* |
| LC Wave 3 | `fattn.cu`: route small-batch (`Q->ne[1] <= 8`) sparse quantized KV attention (`K->ne[1] > 2048`) to `fattn-vec` | *(enabled on `gfx1100`)* |

## Apply, Build & Run

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git checkout 59b7165
git apply /path/to/waves1-9-over-59b7165.patch
cmake -B build-hip -DGGML_HIP=ON -DGGML_VULKAN=OFF -DGPU_TARGETS=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q4_0-q4_0;q5_0-q4_0;q5_1-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3"
cmake --build build-hip --target llama-server llama-cli llama-bench -j16

# 64K context (default, ~18.6 GiB VRAM on 20 GiB RX 7900 XT):
MODEL=/path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
LLAMA_SERVER=./build-hip/bin/llama-server \
./run-qwen4-35b-a3b.sh

# 32K context with MTP speculative decoding:
MTP=1 CTX=32768 MODEL=/path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
LLAMA_SERVER=./build-hip/bin/llama-server \
./run-qwen4-35b-a3b.sh
```

See [benchmark-log.md](benchmark-log.md) for the full Wave 0–6 progression, `roctracer` metrics, and VRAM notes.
