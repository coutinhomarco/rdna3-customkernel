# Wave 15: RDNA3 (`gfx1100`) Speculative Decoding Latency Reduction (`llama.cpp` + `dflash2`, Phases 0–4)

**Hardware:** AMD Radeon RX 7900 XT (`gfx1100`, 84 CUs, 20,464 MiB GDDR6, 80 MiB Infinity Cache, ROCm/HIP 7.x)  
**Target Model:** `Qwen4-35B-A3B-UD-IQ3_S` + `Qwen4-35B-A3B-DFlash2-Q6_K` (`nmax=3`, `-ctk q5_0 -ctv q4_0`, `-ub 512`, `CHUNK=512`)  
**Base Engine:** `llama.cpp-rocm` (`wave12-qwen4-opt`, Wave 14 `92a92dc` -> Wave 15 `9e2f6a1`)

## Executive Summary

Starting from Wave 14 (`92a92dc`), we executed a strict 5-phase latency reduction campaign (**Phase 0 → Phase 4**) with a mandatory correctness gate (**100% bit-exact greedy SHA-256 parity `2fb4d6351d631be0`**, `acc = 164/462`, zero extra VRAM, zero GTT spill) on every committed phase:

| Metric (`coding`, `n_predict=320`, `K=3`) | Wave 14 Baseline (`806b5fe`) | **Wave 15 Final (`9e2f6a1`)** | Delta |
|---|---:|---:|---:|
| **Unprofiled Step Latency (med / P95)** | `16.811 / 17.504 ms` | **`14.013 / 14.395 ms`** | **`-2.798 ms` (`-16.6%`)** |
| **Target Verify GPU (`tgt_gpu`, med)** | `13.889 ms` | **`12.486 ms`** | **`-1.403 ms` (`-10.1%`)** |
| **Draft Forward GPU (`dft_gpu`, med)** | `1.190 ms` | **`1.115 ms`** | **`-0.075 ms` (`-6.3%`)** |
| **Target Verify CPU + Draft Host Gap** | `0.559 + 0.584 ms` | **`0.006 + 0.027 ms`** | **`-1.110 ms` (`-97%`)** |
| **Traced (`roctracer`) Wall / Cycle** | `38.05 ms` | **`19.953 ms`** | **`-18.10 ms` (`1.91×`)** |
| **GPU Kernel Launches / Cycle** | `2,459` | **`2,056`** | **`-403` (`-16.4%`)** |
| **Active GPU Compute / Cycle (`roctracer`)** | `~11.40 ms` | **`10.512 ms`** | **`-0.89 ms`** |
| **Pre-Graph Host H2D Copies / Cycle** | `29` (`SET_ASYNC`) | **`3`** (`SET_STAGED`) | **`-26` (`-89.7%`)** |
| **Eager Graph Fallbacks (128 steady steps)** | `2` | **`0`** | **Eliminated** |
| **Throughput (`coding`, unprofiled)** | `119.40 t/s` | **`143.61 t/s`** | **`+24.21 t/s` (`+20.3%`)** |
| **Greedy SHA-256 Parity (`320` tok)** | `2fb4d6351d631be0` | **`2fb4d6351d631be0`** | **100% Bit-Exact (0 ULP)** |

### Final Release Validation (`-DLLAMA_SPEC_TIMING_TRACE=OFF`, `ctx=65536`, `K=3`, `n_predict=256`)

Measured on the clean release binary (`9e2f6a1`, [`data/final_release_short.json`](data/final_release_short.json), [`data/final_release_60k.json`](data/final_release_60k.json)):

| Context Depth | Coding | Reasoning | Tool Call | Edit/Copy | PT-BR | Core 3 Avg | All-5 Avg | Prefill | Peak VRAM / GTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`d=0` (`ctx=64K`)** | **`142.58 t/s`** | **`207.14 t/s`** | **`140.33 t/s`** | **`155.39 t/s`** | **`118.70 t/s`** | **`163.35 t/s`** | **`152.83 t/s`** | `2,090 t/s` (`p=385`) | `19,331.1 / 72.1 MiB` |
| **`62.8K–63.3K` (`ctx=64K`)** | **`129.79 t/s`** | **`178.47 t/s`** | **`117.20 t/s`** | — | — | **`141.82 t/s`** | — | **`3,167.2 t/s`** | `19,406.9 / 80.1 MiB` |

---

## Phase 0: Unprofiled Ground-Truth Instrumentation & Profiler Distortion Check

`roctracer` intercepts non-graph host HIP calls, inflating baseline step time from **`16.811 ms` to `38.05 ms`** and making the inter-kernel AQL dispatch gap appear to be `~3.15 µs` instead of the real unprofiled **`~1.1 µs`** on RX 7900 XT.

We added compile-time-gated (`-DLLAMA_SPEC_TIMING_TRACE=ON`, OFF by default in Release) `steady_clock` timestamps + a non-stalling 16-slot `hipEventElapsedTime` ring around all 7 speculative cycle boundaries ([`patches/0001-*.patch`](patches/0001-perf-spec-Phase-0-compile-gated-unprofiled-7-phase-t.patch)), and ran 128 steady-state cycles without `roctracer` ([`data/phase0_results.json`](data/phase0_results.json)):

| Phase Metric (med / P95 ms) | Config A (Default) | Config B (`HSA_ENABLE_SDMA=0`) | Config C (`SDMA=0, AMD_DIRECT_DISPATCH=1`) |
|---|---:|---:|---:|
| **`step_total_ms`** | **`16.811 / 17.504`** | `16.920 / 19.618` | `17.011 / 18.405` |
| `t_target_prep_ms` | `0.012 / 0.017` | `0.012 / 0.015` | `0.012 / 0.014` |
| `t_target_gpu_ms` | `13.889 / 14.084` | `13.904 / 15.616` | `13.913 / 14.809` |
| `t_target_verify_cpu_ms` | `0.559 / 1.042` | `0.559 / 1.054` | `0.559 / 1.045` |
| `t_draft_kv_prep_ms` / `gpu_ms` | `0.054 / 0.119` | `0.051 / 0.119` | `0.052 / 0.119` |
| `t_draft_host_gap_ms` | `0.584 / 1.084` | `0.582 / 1.076` | `0.584 / 1.073` |
| `t_draft_fwd_prep_ms` / `gpu_ms` | `0.362 / 1.190` | `0.325 / 1.191` | `0.344 / 1.192` |
| `t_draft_d2h_next_ms` | `0.006 / 0.009` | `0.006 / 0.010` | `0.006 / 0.009` |
| **Throughput (`tok/s`)** | **`119.40`** | `117.99` | `118.06` |

- **Takeaway:** `HSA_ENABLE_SDMA=0` hurt both median and P95 (`+2.1 ms` P95); default SDMA was retained. Config D telemetry revealed `29` pre-graph `SET_ASYNC` copies/cycle (`19 TGT + 4 DFT_KV + 6 DFT_FWD`), `0/128` draft `cgraph` reuse, and `2` eager graph fallbacks at the `n_kv` `256 -> 512` boundary.

---

## Per-Phase Breakdown & Progression

| Phase | Patch / Commit | Mechanisms | Launch Δ | Step (med / P95) | `tgt_gpu` / `dft_gpu` | `tok/s` | Eager | Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| **0** | [`0001`](patches/0001-perf-spec-Phase-0-compile-gated-unprofiled-7-phase-t.patch) (`806b5fe`) | 7-phase `steady_clock` + non-stalling `hipEvent` ring | 0 (`2,459`) | `16.811 / 17.504 ms` | `13.889 / 1.190 ms` | `119.40` | 2 | Baseline |
| **1** | [`0002`](patches/0002-perf-spec-Phase-1-staged-H2D-scatter-2-slot-draft-gr.patch) (`0f36aac`) | **1.1** 4-slot 512 KB `hipHostMalloc` staging + `rdna3_batched_d2d_copy` (`29 -> 3` H2D copies); **1.2** 2nd `(sched_embd_row, gf_res_embd_row)` slot in `llama_context` (`DFT_KV`/`DFT_FWD` `cgraph` reuse `0 -> 128/128`, build `408 -> 2 µs`); **1.3** 2-stage 16-block `float4` deterministic GPU greedy argmax (`3.97 MB -> 16 B` D2H, `verify_cpu 559 -> 6 µs`, `dft_host_gap 584 -> 27 µs`) | +5 | `15.483 / 15.852 ms` | `13.890 / 1.185 ms` | `129.48` | 2 | **EXACT** |
| **2** | [`0003`](patches/0003-perf-spec-Phase-2-32-slot-LRU-graph-cache-zero-eager.patch) (`72869a2`) | 32-slot LRU HIP Graph pool (60s TTL), in-place `prev_properties_changed` KV-bucket update (eliminating post-warmup eager fallback), 1-chunk small draft graphs (`<= 1024` nodes), keeping `CHUNK=512` on large target graphs | 0 | `15.392 / 16.071 ms` | `13.881 / 1.176 ms` | `130.15` | **0** | **EXACT** |
| **3A** | [`0004`](patches/0004-perf-spec-Phase-3A-fuse-HC-scale-silu-Q8_1-81-sites-.patch) (`5cda099`) | `rdna3_scale_silu_q8_256` (`81/81` Hyper-Connection sites/step) + `add_alloc_dep` anti-aliasing | `-81` | `15.285 / 15.554 ms` | `13.709 / 1.175 ms` | `131.60` | **0** | **EXACT** |
| **3B** | [`0005`](patches/0005-perf-spec-Phase-3B-GDN-fusions-concat_dim1_vec4-conv.patch) (`0c8d556`) | `concat_dim1_vec4` (`concat.cu`, fixing 7-workgroup bottleneck on `[8192, 7]`, `-184 µs` alone!), `rdna3_gdn_conv_silu_l2norm_128` (`30×`, contiguous `float4` 0-ULP RMSNorm), `rdna3_gdn_decay_gates_f32` (`30×`), `rdna3_gdn_norm_sigmoid_q8_128` (`30×`) | `-210` | `14.328 / 14.650 ms` | `12.759 / 1.170 ms` | `140.70` | **0** | **EXACT** |
| **3C** | [`0006`](patches/0006-Phase-3C-fuse-QSA-FWHT-64-gate-Q8-and-RMSNorm-RoPE-F.patch) (`02c143c`) | `rdna3_attn_fwht64_sigmoid_mul_q8` (`10×`, bit-exact `roundf(y/d)` + `d * sum(q)` Q8_1 emission) + `rdna3_rms_norm_mul_rope_fwht256_f32` (`20×` Q/K norm+mRoPE+FWHT-256) | `-50` | `14.174 / 14.443 ms` | `12.593 / 1.170 ms` | `142.05` | **0** | **EXACT** |
| **3D** | [`0007`](patches/0007-Phase-3D-2-stage-RDNA3-block-Top-K-for-dflash2-and-f.patch) (`9e2f6a1`) | 2-stage single-pass block Top-K (`rdna3_topk_part` + `rdna3_topk_final`, replacing 10-launch 4-pass radix Top-K for `dflash2`, `-8` launches / `-55 µs`) + fused `rdna3_swiglu_q8_f32` (`45×`: 40 TGT shared experts + 5 DFT layers, bit-exact Q8_1 cache emission) | `-53` (`2,056`) | **`14.013 / 14.395 ms`** | **`12.486 / 1.115 ms`** | **`143.61`** | **0** | **EXACT** |

---

## Phase 4: Roofline Bandwidth Audit, MoE Reuse & `dflash2` `K` Re-Sweep

### 4.1 & 4.2 Roofline & MoE Infinity-Cache Finding
From exact GGUF tensor footprints and the final `roctracer` trace (`B = K+1 = 4`):
- **`mul_mat_vec_q_moe`** (`80×/cyc`, `2.332 ms`): 40 layers × 8 experts × 4 tokens = `1.95 GB` gross (`~1.40–1.58 GB` unique active experts) → **`590–678 GB/s`** (**87–99% of ~680 GB/s practical STREAM**). Because one layer's active experts (`~35 MB`) fit completely inside the RX 7900 XT's **80 MiB Infinity Cache**, experts shared across tokens in a `B=4` verification batch are already served from L3 at ~2 TB/s.
- **`mul_mat_vec_q`** (`411×/cyc`, `2.999 ms`, `~1.49 GB` dense projections + `output.weight` `417 MB` + `dflash2` LM head → `497 GB/s`).
- **`mul_mat_q_few_wmma`** (`60×/cyc`, `1.400 ms` + `60× quantize_mmq_few_q8_1`, `692 MB` `Q5_K` `attn_qkv_gate` + `ssm_out` → `468 GB/s`).

### 4.3 `dflash2` `--spec-draft-n-max` Re-Sweep (`K ∈ {3..7}`, [`data/phase4_ksweep.json`](data/phase4_ksweep.json))

| `n_max` (`B`) | Coding (`tok/s` / `E[A]`) | Reasoning (`tok/s` / `E[A]`) | Tool Call (`tok/s` / `E[A]`) | 3-Workload Mean |
|---:|---:|---:|---:|---:|
| **3 (`B=4`)** | **`143.85`** (`2.065`) | `217.31` (`3.180`) | **`147.48`** (`2.134`) | **`169.55 t/s`** |
| 4 (`B=5`) | `135.20` (`2.224`) | `214.88` (`3.573`) | `123.01` (`2.025`) | `157.70 t/s` |
| 5 (`B=6`) | `131.18` (`2.239`) | **`231.33`** (`4.025`) | `127.42` (`2.201`) | `163.31 t/s` |
| 6 (`B=7`) | `126.81` (`2.239`) | `223.85` (`4.077`) | `120.23` (`2.106`) | `156.96 t/s` |
| 7 (`B=8`) | `119.79` (`2.210`) | `224.23` (`4.130`) | `113.63` (`2.086`) | `152.55 t/s` |

`K = 3` (`B = 4`) remains the strict global optimum for general workloads (`169.55 t/s` mean). `K = 4` (`B = 5`) hits a `+2.1 ms/step` cliff because `Q6_K` `output.weight` crosses `mmq_few_wmma`'s `min_ncols = 5` threshold while adding +25% MoE evaluations.

---

## Final `roctracer` 5-Step Sanity Breakdown (Commit `9e2f6a1`)

- **Total GPU ops/cycle:** `2,056.0` (`qid=1` Target: `1,842.0`, `qid=2` Draft: `214.0`; **`-403.0`** vs. `2,459` baseline)
- **Active GPU time/cycle:** `10.512 ms` (`qid=1`: `9.545 ms`, `qid=2`: `0.967 ms`)
- **HIP Graph launches/cycle:** `16.0` (`14 TGT + 1 DFT_KV + 1 DFT_FWD`), **0 SDMA prep spikes**, **0 eager fallbacks** (128 steady steps).

| Rank | Kernel | Calls/cyc | Active ms/cyc | µs/call |
|---:|---|---:|---:|---:|
| 1 | `mul_mat_vec_q` | 411.0 | 2.999 ms | 7.30 |
| 2 | `mul_mat_vec_q_moe` | 80.0 | 2.332 ms | 29.16 |
| 3 | `mul_mat_q_few_wmma` | 60.0 | 1.400 ms | 23.34 |
| 4 | `flash_attn_ext` | 15.0 | 0.332 ms | 22.16 |
| 5 | `gated_delta_net` | 30.0 | 0.239 ms | 7.95 |
| 6 | `topk_moe_cuda` | 40.0 | 0.229 ms | 5.72 |
| 7 | `mul_mat_vec_f` | 46.4 | 0.227 ms | 4.89 |
| 8 | `k_get_rows_float` | 126.0 | 0.181 ms | 1.44 |
| 9 | `dsv4_hc_pre_f32` | 80.0 | 0.164 ms | 2.05 |
| 10 | `dsv4_hc_post_f32` | 80.0 | 0.150 ms | 1.88 |

**All 16 RDNA3 fused/Phase 1–3D kernels confirmed active in steady state:** `rdna3_batched_d2d_copy` (`3×`, `17 µs`), `argmax_f32_part` + `argmax_f32_final` (`1×`, `8 µs`), `concat_dim1_vec4` (`30×`, `33 µs`), `rdna3_scale_silu_q8_256` (`81×`, `111 µs`), `rdna3_gdn_conv_silu_l2norm_128` (`30×`, `59 µs`), `rdna3_gdn_decay_gates_f32` (`30×`, `64 µs`), `rdna3_gdn_norm_sigmoid_q8_128` (`30×`, `55 µs`), `rdna3_attn_fwht64_sigmoid_mul_q8` (`10×`, `25 µs`), `rdna3_rms_norm_mul_rope_fwht256_f32` (`20×`, `95 µs`), `rdna3_swiglu_q8_f32` (`45×`, `65 µs`), `rdna3_topk_part` + `rdna3_topk_final` (`1×`, `24.6 µs`), plus existing Wave 12–14 `rdna3_hc_rms_norm_mul_q8_2048` (`96×`), `rdna3_shgate_sigmoid_mul_add_f32` (`40×`), and `rdna3_dflash2_conv_k2_f32` (`20×`).

---

## Rejected / Reverted Experiments

| Candidate | Measured Impact | Why Rejected |
|---|---|---|
| `HSA_ENABLE_SDMA=0` (+ `AMD_DIRECT_DISPATCH=1`) | `119.40 -> 117.99 t/s` (`P95 17.50 -> 19.62 ms`) | Compute-queue blits hurt tail latency on RX 7900 XT; kept default SDMA + staged pinned H2D. |
| `GGML_CUDA_GRAPH_CHUNK_SIZE=0` (1-chunk target graph) | `130.11 -> 107.75 t/s` (`-22.4 t/s`) | Saves `39 µs` steady-state, but ROCclr `hipGraphInstantiate` scales quadratically with node count (`~263.6 ms` spike × 2 vs `27 ms` at `CHUNK=512`). Kept `CHUNK=512` for `> 1024`-node graphs and `1` chunk for small draft graphs. |
| `GGML_RDNA3_MMVQ_MMID_MAX=2` (grouped `MMQ` MoE at `B=4`) | `143.44 -> 119.30 t/s` (`+1.86 ms/step`) | 16-row WMMA tile padding wastes 75–93% of lanes across 25–30 unique experts, while `mmvq_moe` already hits 87–99% practical STREAM via the 80 MiB Infinity Cache. |
| `MMQ_FEW_MIN=5` (route `Q4_K`/`Q5_K` `B=4` to `mmvq`) | `143.61 -> 146.18 t/s` (`13.829 ms/step`, `-0.184 ms`) | Real speedup (`-60` `quantize_mmq_few_q8_1`), but FP16-scale `block_q8_1` vs FP32-scale `DS4` WMMA flipped a razor-thin token-2 tie (`"Here is"` -> `"Here's"`). Reverted to uphold strict 0-ULP greedy parity. |
| `rdna3_cache` reuse on `MUL_MAT_ID` (`3D2_mmid`) | `14.134 -> 14.002 ms` (`-128 µs`) | `dsv4_hc_pre_f32` previously emitted `sum(y)` instead of exact `d * sum(q)`, causing a 1-ULP Q8_1 diff vs `quantize_q8_1` on MoE experts. Reverted to preserve strict Phase 0 baseline SHA-256 (`2fb4d6351d631be0`). |

---

## How to Apply & Reproduce

```bash
# On top of Wave 14 (92a92dc):
git apply outputs/wave15-spec-latency-reduction/patches/wave15-phases0-4-over-wave14-92a92dc.patch
# Or apply individual phase commits with git am outputs/wave15-spec-latency-reduction/patches/000*.patch

# Build Release binary (timing trace OFF by default):
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DLLAMA_SPEC_TIMING_TRACE=OFF
cmake --build build --target llama-server -j$(nproc)

# Optional: build with Phase 0 7-phase unprofiled timing trace:
cmake -B build -DLLAMA_SPEC_TIMING_TRACE=ON
cmake --build build --target llama-server -j$(nproc)
python3 outputs/wave15-spec-latency-reduction/tools/phase0_bench.py --out-dir ./phase0_out --configs A
```

All Wave 15 optimizations default to **ON** on `gfx1100` (each individually toggleable via `GGML_RDNA3_*=0` for clean A/B bisection; see [`docs/ENV_FLAGS.md`](../../docs/ENV_FLAGS.md)).
