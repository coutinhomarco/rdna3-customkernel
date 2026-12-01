# Inkling-2-Mini (RDNA3 `gfx1100` — Waves 1–9)

Custom HIP / RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT, 84 CUs, Wave32) kernel optimizations and op-chain fusions for **Inkling-2-Mini** (`inkling2_loop`) with **DSpark** speculative decoding (`dflash` + `dspark`).

- **Target model:** `Inkling-2-Mini-UD-Q3_K_XL.gguf` (`inkling2_loop`, 24 physical / 48 logical blocks, `loop.core_start=6`, `core_end=18`, `num_loops=3`, 128 experts / 8 active, `d_model=2304`, `n_ff=1152`, `NVFP4` MoE + `Q8_0` attn + `Q5_K` LM head)
- **Draft model:** `dspark-Inkling-2-Mini-Q8_0.gguf` (`dflash` + `dspark` markov rank 256, `block_size=8`, `Q8_0`/`BF16`/`F32`)
- **Upstream base:** `ggml-org/llama.cpp` `441d04598`
- **Patch:** [`waves1-9-over-441d04598.patch`](waves1-9-over-441d04598.patch)

## Headline Results (`n_max=4`, `64K` ctx, `q5_0`/`q4_0` KV)

| Stage | Copy tok/s (median) | Coding tok/s (median) | Copy Draft | Copy `sha256[:16]` |
|---|---:|---:|---|---|
| Stock HIP Baseline (`441d04598`) | 133.91 | 104.25 | — | `d16cac8b7910a43a` |
| **Waves 1–9 (`af79fe097`)** | **157.63** *(+17.7%)* | **104.32** | **306/306** *(coding: 261/485)* | **`d16cac8b7910a43a`** |

Copy output is **bit-exact** (`sha256[:16] = d16cac8b7910a43a`) with `306/306` draft acceptance.

## Summary of Waves 1–9

| Wave | Key Changes | Env Flag |
|---|---|---|
| Wave 1 | Bit-exact VALU `ggml_cuda_ue4m3_to_fp32`, `rdna3_act_cache`, vectorized `depth_mix_rdna3_f32<256, {1,3}>` | `GGML_RDNA3_ACT_CACHE=1`, `GGML_RDNA3_INKLING2=1` |
| Wave 2 | Fused `weighted_rms_q8_kernel<2304, true>` (`rdna3/rms-wave.cuh`) | `GGML_RDNA3_RMS_WAVE=1` |
| Wave 3 | Fused `l2_clip/rms + FWHT<128/64> + set_rows(q5_0/q4_0)` (`rdna3/attn-fwht.cuh`) | `GGML_RDNA3_ATTN_FWHT=1` |
| Wave 4 | Fused `situ_q8_kernel<1152, true>` (`rdna3/situ-q8.cuh`), `depth_mix Q=4`, `vec_dot_q8_0_q8_1` `int2` loads | `GGML_RDNA3_SITU_Q8=1` |
| Wave 5 | Fused `depth_mix_rms_q8_kernel<2304, true>` (`rdna3/depth-mix-rms.cuh`), `loop_ctrl_down_rdna3_f32<256>`, hoisted `wqkv_gate` | `GGML_RDNA3_DEPTH_MIX_RMS=1` |
| Wave 6 | Enabled `fwht_64_sigmoid_mul_q8_kernel` in-place aliasing (`rdna3/post-fa-fwht.cuh`), `bf16_mv_k256_kernel` (`rdna3/bf16-mv.cuh`) | `GGML_RDNA3_POST_FA_FUSE=1`, `GGML_RDNA3_BF16_MV=1` |
| Wave 7 | Fused `CONT(VIEW_3D)` into `loop_ctrl`, `loop_ctrl_up_rdna3_f32`, bit-exact `vec_dot_nvfp4_q8_1` `int2` loads | *(uses `GGML_RDNA3_INKLING2=1`)* |
| Wave 8 | Merged `qkv_prep_q5_q4_kernel` mega-kernel, fused `moe_weighted_reduction` into `short_conv_f32<false, true, true>` | *(uses `ATTN_FWHT` / `INKLING2`)* |
| Wave 9 | Branchless `ggml_cuda_ue4m3_to_fp32`, `NVFP4` MoE `rows_per_block=4` | `GGML_RDNA3_NVFP4_RPB4=1` |

## Apply, Build & Run

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git checkout 441d04598
git apply /path/to/waves1-9-over-441d04598.patch
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_FA_Q5_0_Q4_0=ON
cmake --build build-hip --target llama-server -j16

MODEL=/path/to/Inkling-2-Mini-UD-Q3_K_XL.gguf \
DRAFT=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf \
LLAMA_SERVER=./build-hip/bin/llama-server \
./run-inkling2-mini.sh
```

See [benchmark-log.md](benchmark-log.md) for the full wave-by-wave progression, Wave 9 GPU kernel profile, and rejected experiments.
