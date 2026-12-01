# Qwen3.6-35B-A3B (MoE + Gated DeltaNet) on RDNA3 — Waves 1–8 + DFlash2 @ 64K

Ports the Wave 1–9 methodology to **Qwen3.6-35B-A3B** (`qwen35moe`: 30 GDN layers + 10 full-attention layers, 256 routed experts / 8 active, 1 shared expert, `d_model=2048`) running **`UD-IQ3_S`** with **DFlash2** speculative decoding on an RX 7900 XT (`gfx1100`, 20 GB, ROCm 7.2.4).

Source branch: `rdna3-qwen36-moe` (head `f5fbd18f8`), branched from `rdna3-exp` (`9bfcf7819`, the Qwen3.8 Wave 1–9 line). Setup: `-c 65536 -ctk q5_0 -ctv q4_0 -ub 512`, HIP Graphs on, `--spec-draft-n-max 4`, greedy.

## Result (short context, median of 3, `n=384`)

| Build | Coding (tok/s) | Exact copy (tok/s) | Filled 60K (tok/s) |
|---|---:|---:|---:|
| Stock HIP (all `GGML_RDNA3_*` off) | 146.37 | 205.90 | — |
| Qwen3.8 Waves 1–9 flags unchanged | 154.31 | 215.49 | — |
| **Wave 8 (this folder)** | **222.32** (max 226) | **293.70** (max 303) | **217.73** (vs 174.65 before Wave 7) |

## Model-specific facts
- **73% of decode bytes are `Q6_K`** (attention/GDN/shared-expert projections + the `248320×2048` LM head). Routed experts: `IQ2_S` gate/up, `IQ4_XS` down (3 layers `Q6_K`). Router, `ffn_gate_inp_shexp`, `ssm_alpha/beta` are `F32`.
- LM head `project_q6_K` reaches **686 GB/s (91% of the 756.9 GB/s HBM ceiling)**.
- DFlash2 draft pass is ~22% of cycle time (4.3 ms); quantized draft KV costs only ~0.57 ms/cycle.

## Waves

| Wave | Commit | Change | Coding / Copy tok/s |
|---|---|---|---|
| 1 | `1f884db59` | Unlock `Q6_K` k=2048/512; `add_weighted_rms<2048>`; F32 `gdn_ab` 32×2048 | 157.2 / 219.6 |
| 2 | `991c8df0d` | New `moe-rdna3.cuh`: `moe_iq2_s_swiglu<2>` (LDS grid), `moe_iq4_xs_down_k512`; MMID max batch 6 | 190.1 / 262.0 |
| 3 | `c54261fe5` | `Q6_K` `u32x2_b2`, LM head r=4, fused Q6_K shared-expert SwiGLU+Q8, inline Q8_1 | 188.7 / 271.2 |
| 4B | `26ab1376f` | 5-in-1 `shexp_gate_combine_2048` | 197.5 / 279.5 |
| 5 | `bcb560c47` | Unlock GDN state / conv-super / gdn-out for 32 heads | 207.9 / 292.0 |
| 6 | `6ff06eecf` | Fused `moe_iq4_xs_down_reduce_k512` + `gdn_out` GLU hook | 220.9 / 292.5 |
| 7 | `b4cd7b404` | `decode-v7` attention for 16Q/2KV, D=256 (60K: 26.2 → 21.0 ms/cycle) | 60K: 174.7 → 218.3 |
| 8 | `f5fbd18f8` | `GGML_OP_RESHAPE` match unlocking `gdn_out_norm_silu_q8<32>` (30×/cycle) | 222.3 / 293.7 |

## Free config sweep (Wave 8, `EXACT=0`)

| Config | VRAM (MiB) | Coding | Copy | 60K |
|---|---:|---:|---:|---:|
| **DFlash2 Q4_K_M, KV q5_0/q4_0, n4 (shipped)** | 16870 | **222.32** | 293.70 | 217.73 |
| Q4_K_M, draft KV f16, n4 | 16910 | 209.17 | 296.83 | 218.98 |
| Q8_0, draft KV f16, n4 | 17154 | 219.14 | 294.50 | 219.37 |
| Q4_K_M, n5 | 16928 | 183.26 | 289.28 | 201.38 |
| Q4_K_M, n6 | 16990 | 174.81 | 289.05 | 197.29 |

`n_max = 4` stays the sweet spot (acceptance drops sharply above it, cycle cost rises); `f16` draft KV / `Q8_0` draft are within noise (+1–3 tok/s on copy / 60K).

## Rejected experiments (do not repeat)
1. `moe_iq2_s_swiglu_q8` with `rows_per_block=32` + inline Q8_1: only 128 workgroups across 84 CUs → 3.93 vs 2.40 ms.
2. `moe_iq2_s_swiglu<4>`: 2.48 vs 2.42 ms for `<2>`.
3. `router_f32_2048_256` custom kernel: 0.546 vs stock 0.477 ms.
4. 7-in-1 `shexp_gate_combine_rms_2048`: never matched.
5. `Q8Q6KPanel32` + double-buffered prefetch: crossed the 96-VGPR cliff, 5–15% slower.

## Files
- [`waves1-8-over-rdna3-exp.patch`](waves1-8-over-rdna3-exp.patch) — diff over `rdna3-exp` (`9bfcf7819`)
- [`benchmark-log.md`](benchmark-log.md) — full baseline, per-wave profiling and sweep log
- [`llm-hip-35b-64`](llm-hip-35b-64) — launcher with the best config (`--64k` / `--128k`, `--dry-run`)

Notes: `coding` varies run to run (non-deterministic acceptance); exact-copy is stable. Run the server outside restrictive sandboxes (needs `/dev/kfd`, `/dev/dri`).
