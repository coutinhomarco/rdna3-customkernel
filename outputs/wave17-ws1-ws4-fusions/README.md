# Wave 17: Checkpoint Batching & Deep Kernel Fusions (WS-1 → WS-4) on RDNA3 (`gfx1100`)

**Target workload:** `Qwen4-35B-A3B-UD-IQ3_S` (40-layer hybrid: 30 GDN + 10 QSA MoE) + `Qwen4-35B-A3B-DFlash2-Q6_K-v2` (`--spec-type draft-dflash2 --spec-draft-n-max 3`), `K=q5_0 / V=q4_0`, `-ub 512`, `GGML_CUDA_GRAPH_CHUNK_SIZE=512`, greedy `temp=0, top_k=1` on **AMD Radeon RX 7900 XT** (20 GB GDDR6, 84 CUs / 42 WGPs, Wave32, ROCm/HIP 7.x).

**Engine commits (`wave12-qwen4-opt`, isolated one commit per workstream, over `eaafcf9a9`):**
1. [`6b0fc83c4`](patches/0001-perf-hip-WS-1-zero-VRAM-batched-HIP-checkpoint-copy-.patch) — **WS-1:** Zero-VRAM batched HIP checkpoint copy (`GGML_RDNA3_BATCH_COPY=1`) & 1 MiB H2D staging (`SLOT_BYTES=1 MiB`).
2. [`4747a6a67`](patches/0002-perf-hip-WS-2-opt-in-zero-copy-mapped-H2D-scatter-GG.patch) — **WS-2 (opt-in `=0`):** Zero-copy mapped pinned H2D scatter (`GGML_RDNA3_MAPPED_H2D=0` default).
3. [`ad27acb0b`](patches/0003-ggml-hip-rdna3-fuse-dflash2-conv_k2-residual-add-rms.patch) — **WS-4d:** Fused `dflash2` `conv_k2 + ADD + RMS_NORM + MUL + Q8_1_EXACT` (`GGML_RDNA3_FUSE_DRAFT_CONV_NORM=1`, `-18` launches/step).
4. [`7ce5ea809`](patches/0004-ggml-hip-rdna3-fuse-MoE-router-GEMV-topk_moe-256-int.patch) — **WS-4c1:** Fused 256-WG atomic last-block MoE Router GEMV + `topk_moe<256>` with partition-function cancellation (`GGML_RDNA3_FUSE_MOE_ROUTER_TOPK=1`, `-40` launches/step).
5. [`2bed8fb0d`](patches/0005-ggml-hip-rdna3-fold-moe_weighted_reduction-inline-in.patch) — **WS-4c2:** Deferred `moe_weighted_reduction_f32` folded inline into `rdna3_shgate_hc_post_rms_norm_mul_q8_2048` & `rdna3_shgate_dsv4_hc_post_f32` (`GGML_RDNA3_FUSE_MOE_RED_SHGATE=1`, `-39` launches/step).
6. [`71f3b5606`](patches/0006-ggml-hip-rdna3-fuse-QSA-keep-fill-K-rope-fwht256-set.patch) — **WS-4b:** Deferred QSA `FILL(keep)` → `rdna3_indexer_topk_mask`, fused `K` `RMS_NORM+MUL+IMRoPE+FWHT256+SET_ROWS(Q5_0)`, and deferred `V` `FWHT64+SET_ROWS(Q4_0)` (`-30` launches/step).

---

## Executive Results Summary

| Metric | Wave 16 + Tap/v2 (`eaafcf9a9`) | **Wave 17 (`71f3b5606`)** | Delta |
|---|---:|---:|---:|
| **Steady-State Step Latency (`coding`, 320 tok, unprofiled med / P95)** | `12.267 / 12.472 ms` | **`11.869 / 12.066 ms`** | **`-0.398 ms` (`-3.2%`)** |
| **Target GPU Wall Time (`t_target_gpu_ms`, unprofiled med)** | `10.823 ms` | **`10.470 ms`** | **`-0.353 ms` (`-3.3%`)** |
| **Draft Forward GPU (`t_draft_fwd_gpu_ms`, unprofiled med)** | `1.022 ms` | **`0.975 ms`** | **`-0.047 ms` (`-4.6%`)** |
| **GPU Kernel Launches / Cycle (`roctracer`)** | `1,185` | **`1,058`** | **`-127` launches (`-10.7%`; `-57.0%` vs W14 `2,459`)** |
| **Post-Prefill Sync D2H Storm (2 checkpoints)** | `322` sync `CopyDeviceToHost` (~204 ms) | **`0` sync D2H** (`12` batched copies, `5.62 ms` GPU; `-121.9 ms` req1) | **Eliminated** |
| **`d=0` Core 3-Workload Avg (`ctx=64K`, `K=3`)** | `244.15 t/s` | **`254.45 t/s`** (`reasoning` **`294.85 t/s`**, **4.47× Stock HIP**) | **`+10.30 t/s` (`+4.2%`)** |
| **`d=0` Extended 5-Workload Avg (`ctx=64K`, `K=3`)** | `234.74 t/s` | **`241.14 t/s`** | **`+6.40 t/s` (`+2.7%`)** |
| **`63.3K` Populated Core Avg (`ctx=64K`, `K=3`)** | `183.16 t/s` (`15.80 ms/step`, `2,954 t/s` pp) | **`187.49 t/s`** (**`15.42 ms/step`**, **`3,019 t/s` pp**) | **`+4.33 t/s` (`-0.38 ms/step`)** |
| **`120K` Populated Core Avg (`ctx=128K`, `K=3`)** | `166.81 t/s` (`17.10 ms/step`, `19,995 / 110 MiB`) | **`171.10 t/s`** (**`16.71 ms/step`**, **`20,018 / 80.1 MiB`**) | **`+4.29 t/s` (`-0.39 ms/step`, 0 spill)** |
| **Greedy 3-Request SHA-256 Parity (ckpt + restore + 320-tok)** | `f6dffd59 / c64a0bc8 / 331d0663` | **`f6dffd59 / c64a0bc8 / 331d0663`** | **100% 0-ULP Bit-Exact** |
| **Register Spill (`llvm-readobj --notes`)** | `0 B` | **`0 B`** across all new kernels | **0 B spill** |

---

## Step-by-Step Isolated A/B Progression

Every optimization was gated by an individual `GGML_RDNA3_*` environment variable, verified for `0 B` VGPR spill, checked with `roctracer` HCC dispatch traces, and gated on **unprofiled** `step_total_ms` + 3-request greedy SHA-256 parity (`tools/verify_ws1_ws2.py`):

| Workstream | Flag (Default) | Ops/Cyc Delta | Unprofiled `step_total_ms` (med) | Unprofiled `coding` (320t) | Key Kernel Metrics | Verdict |
|---|---|---:|---:|---:|---|---|
| **WS-1** | `GGML_RDNA3_BATCH_COPY=1` | `0` (`q0_D2H: 322 → 0`) | `12.239 ms` (steady) | `203.53 t/s` | `req1_ckpt: 1088.9 → 967.0 ms` (`-121.9 ms`); `0 B` VRAM / `0 B` GTT | **KEPT (default `1`)** |
| **WS-2** | `GGML_RDNA3_MAPPED_H2D=0` | `-3` (`win_H2D: 2 → 0`) | `12.239 → 12.278 ms` (`+39 µs`, P95 `+553 µs`) | `203.53 → 202.24 t/s` | Direct PCIe shader reads of `70+37 KB` slabs slower than SDMA burst + VRAM scatter; saves `7 MiB` VRAM | **OPT-IN (default `0`)** |
| **WS-3** | *(audited)* | — | — | — | 32-slot LRU graph cache already yields `0` eager / `0` mid-gen rebuilds (`128/128`); `CHUNK=0` already rejected in W15 (`-22.4 t/s` quadratic `hipGraphInstantiate` pauses) | **ALREADY SOLVED** |
| **WS-4d** | `GGML_RDNA3_FUSE_DRAFT_CONV_NORM=1` | `1185 → 1167` (**`-18`**) | `12.222 → 12.128 ms` (**`-94 µs`**) | `202.94 → 204.59 t/s` | `t_draft_fwd_gpu_ms: 1.022 → 0.975 ms` (`-47 µs`); `19 VGPR`, `68 B LDS`, `0 B` spill; 9/9 layer sites | **KEPT (default `1`)** |
| **WS-4c1** | `GGML_RDNA3_FUSE_MOE_ROUTER_TOPK=1` | `1167 → 1127` (**`-40`**) | `12.257 → 11.966 ms` (**`-291 µs`**, P95 `-510 µs`) | `203.19 → 206.73 t/s` | 256-WG atomic last-block (`9.76 µs` vs `5.12+5.84 µs` + gap); `42–43 VGPR`, `0 B` spill; breaks `<12.0 ms/step` | **KEPT (default `1`)** |
| **WS-4c2** | `GGML_RDNA3_FUSE_MOE_RED_SHGATE=1` | `1127 → 1088` (**`-39`**) | `11.995 → 11.932 ms` (**`-63 µs`**) | `207.16 → 207.42 t/s` | `t_target_gpu_ms: 10.616 → 10.553 ms`; `27 VGPR`, `72 B LDS`, `0 B` spill (0 extra VGPRs) | **KEPT (default `1`)** |
| **WS-4b1** | *(reverted)* `QSA_FATTN_VEC_SHORT` | `1088 → 1068` (`-20`) | `11.961 → 12.185 ms` (**`+224 µs` slower**) | *(1-tok drift)* | At `n_kv <= 2048`, `fattn-mma-f16` (WMMA) beats `fattn-vec` by `209 µs` even including 2 dequant kernels | **REJECTED & REVERTED** |
| **WS-4b2/3/4** | `QSA_FILL_TKM_DEFER` + `K_ROPE_FWHT_SET_ROWS` + `V_FWHT64_SET_ROWS` (`=1`) | `1088 → 1058` (**`-30`**) | `11.967 → 11.932 ms` (`11.869 ms` clean re-run) | `207.83 → 209.83 t/s` | `t_target_gpu_ms: 10.584 → 10.525 ms` (`10.470 ms` clean); `34 / 52 / 66 VGPR`, `0 B` spill | **KEPT (default `1`)** |
| **WS-4a** | *(reverted)* `HC_DOWN_UP` coop | `1058 → 974` (`-84`) | `11.869 → 12.873 ms` (**`+1.004 ms` slower**) | `209.83 → 198.51 t/s` | `hipLaunchCooperativeKernel` captures cleanly in HIP Graphs (`27–50 VGPR`, `0 B` spill), but ROCclr GWS/CP drain + `grid.sync()` adds `+12.5 µs`/site × 80 = `+1.004 ms` | **REJECTED & REVERTED** |

---

## Full Long-Context Validation (`d=0`, `63.3K`, `120K`, `K=3 Q6_K-v2`)

Measured with [`tools/run_w17_full.sh`](tools/run_w17_full.sh) (`n_predict=256`, greedy `temp=0`):

| Config | Cached Tokens | Core Avg | All Avg | Coding | Reasoning | Tool Call | Edit/Copy | PT-BR | Prefill | VRAM / GTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`w17_short_k3`** (`ctx=64K`) | `0` | **`254.45 t/s`** | **`241.14 t/s`** | `203.57` (`12.04 ms`) | **`294.85`** (`12.01 ms`) | **`264.94`** (`11.88 ms`) | `259.64` (`12.12 ms`) | `182.70` (`11.83 ms`) | — | `19,361 / 74 MiB` |
| **`w17_60k_k3`** (`ctx=64K`) | `63,313` | **`187.49 t/s`** | `187.49 t/s` | `169.82` (`15.48 ms`) | **`203.31`** (`15.30 ms`) | `189.35` (`15.48 ms`) | — | — | **`3,019.4 t/s`** | `19,433 / 104 MiB` |
| **`w17_120k_k3`** (`ctx=128K`) | `120,049` | **`171.10 t/s`** | `171.10 t/s` | `145.13` (`16.73 ms`) | **`189.30`** (`16.63 ms`) | `178.87` (`16.77 ms`) | — | — | `2,864.2 t/s` | `20,018 / 80 MiB` |

Raw JSONs: [`data/w17_short_k3.json`](data/w17_short_k3.json) · [`data/w17_60k_k3.json`](data/w17_60k_k3.json) · [`data/w17_120k_k3.json`](data/w17_120k_k3.json).

---

## Key RDNA3 Hardware Findings from Wave 17

1. **Atomic last-block (`WS-4c1`) beats cooperative grid sync (`WS-4a`) decisively inside ROCm 7.x HIP Graphs:**
   - **Atomic last-block** (`rdna3_moe_router_topk_256`, 256 WGs × 256 threads): 255 blocks exit immediately after `__hip_atomic_store(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)` + `__hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)`, while the 256th block resets `counter = 0` and runs top-8 directly on logits (algebraically cancelling the 256-expert softmax denominator $Z$ when `with_norm && norm_bias == 0`, evaluating `expf()` only on the 8 winners). Zero spin-waiting, zero CP GWS drain, **100% HIP-graph-safe**, `-291 µs/step` unprofiled (`-510 µs` P95).
   - **Cooperative grid sync** (`hipLaunchCooperativeKernel` + `cooperative_groups::this_grid().sync()`): verified working & deadlock-free inside ROCm 7.x HIP Graphs (`tools/test_coop_graph.cpp`), **but** ROCclr emits a heavy GWS/CP drain around every cooperative graph node, regressing unprofiled decode by **`+12.5 µs` per site × 80 = `+1.004 ms/step`**. Never fuse two bandwidth-bound multi-WG stages via `hipLaunchCooperativeKernel` inside an unrolled HIP Graph on RDNA3.
2. **Direct PCIe mapped reads (`WS-2`) lose to SDMA burst + VRAM scatter on unprofiled timing:** Even though `GGML_RDNA3_MAPPED_H2D=1` removes all `CopyHostToDevice` ops in `roctracer`, reading `70 KB + 37 KB` slabs over PCIe directly from a shader adds `+82 µs` GPU active time and `+39 µs` med / `+553 µs` P95 unprofiled. Keep SDMA burst + VRAM scatter as default (`MAPPED_H2D=0`, opt-in for `-7 MiB` VRAM).
3. **Always guard multi-op fusions with `add_alloc_dep`:** Adding `add_alloc_dep` for `hidden`/`dynamic`/`base`/`res_t` in WS-4d jumped fusion coverage from `4/9` → `9/9` draft sites; adding `add_alloc_dep` for `experts`/`weights` across `shexp` in WS-4c2 unlocked all `39/39` `HC_POST` MoE layers cleanly with zero buffer aliasing.
4. **Keep `fattn-vec` gated at `K->ne[1] > 2048`:** At short context (`n_kv <= 2048`), RDNA3 WMMA `fattn-mma-f16` beats `fattn-vec` by `~209 µs/step` even after paying for two `dequantize_block` launches per QSA layer.
