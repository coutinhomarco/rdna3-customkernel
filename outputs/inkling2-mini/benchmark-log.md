# Inkling-2-Mini Benchmark & Profiling Log (RX 7900 XT, `gfx1100`)

All benchmarks run with `scripts/quick-bench.py --task both -n 384 --repeats 3` (`-c 65536`, `-ctk q5_0 -ctv q4_0`, `--spec-type draft-dflash --spec-draft-n-max 4`).

## Wave-by-Wave Progression

| Stage | Commit | Copy tok/s (median) | Coding tok/s (median) | Copy Draft | Copy `sha256[:16]` |
|---|---|---:|---:|---|---|
| Baseline | `441d04598` | 133.91 | 104.25 | — | `d16cac8b7910a43a` |
| Wave 1 | `382e2ead9` | 140.34 | — | — | `d16cac8b7910a43a` |
| Wave 2 | `beec1b290` | 140.34 | 104.41 | — | `d16cac8b7910a43a` |
| Wave 3 | `d88f19112` | 143.05 | — | — | `d16cac8b7910a43a` |
| Wave 4 | `855e81bb9` | 145.28 | — | — | `d16cac8b7910a43a` |
| Wave 5 | `1c5bcf9d5` | 145.52 | — | — | `d16cac8b7910a43a` |
| Wave 6 | `8bafef48c` | 152.16 | 96.87 | 306/306 | `d16cac8b7910a43a` |
| Wave 7 | `9c98192ae` | 154.28 | 101.42 | 306/306 | `d16cac8b7910a43a` |
| Wave 8 | `e38573720` | 154.81 | 102.36 | 306/306 | `d16cac8b7910a43a` |
| **Wave 9** | **`af79fe097`** | **157.63** | **104.32** | **306/306** | **`d16cac8b7910a43a`** |

## Wave 9 GPU Kernel Profile (`coding` decode, `GGML_CUDA_DISABLE_GRAPHS=1`, 16,384 launches, 289.170 ms)

### Family Breakdown
| Family | Time (ms) | % Share |
|---|---:|---:|
| Other kernels (`mul_mat_q`, `short_conv`, `loop_ctrl`, `depth_mix`, `qkv_prep`, `bf16_mv`, etc.) | 157.057 | 54.31% |
| Quantized weight matvec (`mmvq`) | 80.757 | 27.93% |
| Row gathers, scatters, copies & concat | 14.282 | 4.94% |
| Other attention | 12.495 | 4.32% |
| RMSNorm | 10.396 | 3.60% |
| Elementwise binary operations | 8.231 | 2.85% |
| Activations and scaling | 3.395 | 1.17% |
| Draft top-k | 2.341 | 0.81% |
| Q8 activation quantization | 0.216 | 0.07% |

### Top 15 Kernels in Wave 9
| Rank | Kernel | Time (ms) | % Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `mul_mat_vec_q_moe<(ggml_type)40, 4, true>` (`NVFP4`) | 34.448 | 11.91% | 373 | 92.35 |
| 2 | `mul_mat_q<(ggml_type)40, 16, ...>` (`NVFP4` prompt eval) | 27.530 | 9.52% | 78 | 352.95 |
| 3 | `mul_mat_vec_q<(ggml_type)8, 5, ...>` (`Q8_0`) | 13.057 | 4.52% | 769 | 16.98 |
| 4 | `mul_mat_vec_q<(ggml_type)8, 1, ...>` (`Q8_0`) | 9.134 | 3.16% | 489 | 18.68 |
| 5 | `short_conv_f32<false, false, false>` | 7.729 | 2.67% | 677 | 11.42 |
| 6 | `mul_mat_vec_q<(ggml_type)8, 4, ...>` (`Q8_0`) | 7.617 | 2.63% | 494 | 15.42 |
| 7 | `mul_mat_q<(ggml_type)8, 48, ...>` (`Q8_0` prompt eval) | 7.530 | 2.60% | 247 | 30.49 |
| 8 | `loop_ctrl_down_rdna3_f32<256, true>` | 6.848 | 2.37% | 637 | 10.75 |
| 9 | `rdna_rms::weighted_rms_q8_kernel<2304, true>` | 6.769 | 2.34% | 789 | 8.58 |
| 10 | `short_conv_f32<false, true, true>` | 6.753 | 2.34% | 370 | 18.25 |
| 11 | `loop_ctrl_up_rdna3_f32` | 6.742 | 2.33% | 640 | 10.53 |
| 12 | `mul_mat_vec_q<(ggml_type)40, 1, true, ...>` (`NVFP4`) | 5.984 | 2.07% | 156 | 38.36 |
| 13 | `mul_mat_q<(ggml_type)18, 16, ...>` (`IQ3_XXS` prompt eval) | 5.704 | 1.97% | 24 | 237.65 |
| 14 | `rdna_attn_fwht::qkv_prep_q5_q4_kernel` | 5.148 | 1.78% | 369 | 13.95 |
| 15 | `topk_moe_cuda<128, true>` | 5.084 | 1.76% | 369 | 13.78 |

## Reverted / Rejected Experiments

1. **`q8_0_decode_once_kernel` & `moe_nvfp4_rdna3_kernel<4>` (Wave 2):** Shrinking WG counts below ~500 or serializing 8 experts inside 1 wave hurt occupancy/latency hiding on 84 CUs.
2. **`moe-nvfp4-down.cuh` (Wave 4):** Cost ~2.8 tok/s vs stock `mul_mat_vec_q_moe` grid.
3. **`rel-bias-rdna3.cuh` (`PAD->MUL_MAT->SUB`, Wave 6):** Computing each `(h, t)` in a separate WG re-read the 64 KB `W` matrix 120× and altered FP32 accumulation order (`152.51 → 150.19` copy tok/s).
4. **`MMVQ_PARAMETERS_RDNA3_0` `rows_per_block=2` for `ncols_dst=2..8` (Wave 7):** Hurt occupancy/VGPR pressure (`152.16 → 151.54` copy tok/s).
5. **`NVFP4` `ncols_dst=1` `rows_per_block=4` & `topk_moe` rewrite (Wave 10):** Combined regressed `157.63 → 156.27` copy; `topk_moe` alone (`157.04` copy / `104.01` coding) did not beat Wave 9.
6. **`qkv_prep_q5_q4_kernel` + `pad_f32` fusion (Wave 10):** Expanding `grid.x` from `10 → 18` spawned `8 * (24*T - 1)` idle blocks while HIP Graphs already hid `pad_f32` launch latency (`157.45` copy / `104.34` coding).
