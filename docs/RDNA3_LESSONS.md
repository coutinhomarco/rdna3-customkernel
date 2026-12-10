# What we learned about RDNA3 (`gfx1100`) inference kernels

Practical, hardware-specific lessons across nineteen waves of work (Waves 1–19). Most apply to any RDNA3 card (7900 XTX/XT/GRE,
7800 XT, 7700 XT…), though the exact thresholds scale with CU count and memory bandwidth.

## 1. Know your ceiling before you optimise

- Measure the **achievable shader read bandwidth** with a streaming kernel on the real tensor sizes. On the
  RX 7900 XT that is **756.9 GB/s** (not the 800 GB/s spec). Our best MatVecs reach 673–705 GB/s (89–93 %).
- Once a kernel is above ~85–90 % of that, the remaining wins are in *removing* kernels (fusion), not tuning them.
- The 80 MB Infinity Cache helps activations/small tensors but not the multi-GB weight stream; don't expect it to
  change MatVec roofline.

## 2. The `cols` ridge point: 5 columns is the sweet spot (Wave 9)

Skinny-batch quantized GEMV is memory-bound until the per-weight-byte VALU work catches up with bandwidth.
On the 7900 XT that crossover sits right around **5 columns**:

| | `cols = 5` (`n_max = 4`) | `cols = 8` (`n_max = 7`) |
|---|---|---|
| Tokens accepted per cycle, coding / copy | 3.36 / 4.85 | 4.34 / 7.53 (+29 % / +55 %) |
| Cycle time @10K / @128K | ~36.5 / ~45.4 ms | ~57.1 / ~73.8 ms (**+56 % / +62 %**) |
| `Q5_K` LM head (874 MB) | ~1.24 ms, ~705 GB/s | 2.01 ms, 435 GB/s |
| GDN scan (48 layers) | 28 µs/layer | 49 µs/layer |
| Decode attention (24Q/4KV, 128K) | 1 pass over KV | **2 passes** (48 > 32 q-heads per 16×G tile) |

Take-aways: (a) the `cols = 8` K-quant panel kernels compile to 106–112 VGPRs, i.e. past the 96-VGPR line where occupancy drops from 16 to 12 waves/SIMD, and the extra dot-products make them VALU-bound;
(b) GQA tiles of 32 query-heads mean `nq × (q/kv heads)` must be ≤ 32 for single-pass attention — at 6 q-heads per
KV head that is `nq ≤ 5`; (c) a model with a different block width or GQA ratio will have a different ridge point.

## 3. Registers and occupancy

- RDNA3 has 1 536 VGPRs per SIMD lane group: **≤ 96 VGPRs → 16 waves/SIMD**, ≤ 128 → 12, ≤ 192 → 8. The decode
  MatVecs live or die on staying under thresholds without scratch spills. Check every kernel:
  `hipcc --save-temps` or read `.vgpr_count` / `.private_segment_fixed_size` from the code-object metadata.
- When widening a kernel (more columns, more rows per wave), drop `rows_per_wave` (e.g. `r = 2 → 1`) before accepting spills.
- Use wave32 (the gfx1100 default) and size `__launch_bounds__` explicitly.

## 4. Memory-access patterns that paid off

| Trick | Where | Effect |
|---|---|---|
| 16-byte `global_load_b128` for scale/min headers instead of 4 narrow loads | decode-once K-quants | −14–20 % per MatVec |
| Coalesced activation panels (`Q8KPanel32`, IQ4 panel) emitted by the producer | all MatVecs | removes 617 pack launches/cycle |
| `b64 + b128` vectorized weight loads | IQ4_XS SwiGLU, `dot_v8` | 673 GB/s (89 %) |
| 2 KB LDS copy of the IQ3 grid table + branchless sign negate | IQ3_S | −32 % isolated |
| Non-temporal loads for streamed K/V and GDN state | attention, GDN scan | −3 % attention @121K, −40 % scan |
| Register-resident Q (no LDS), 16 waves for Q·Kᵀ | decode attention | −29…−37 % attention |

`__builtin_nontemporal_load` works; inline `global_load … slc` asm did not link cleanly with LLVM 24 — use the builtin
on an `aligned(2)` typedef.

## 5. Staying bit-exact while changing everything

- Keep FMA ordering fixed with `__fmaf_rn` / `__fmul_rn`; avoid `v_fma_mix_f32` (half-rate, different rounding).
- Replace 32-bit `v_mul_lo_u32` with `__mul24` only after proving the operand range (K-quant scales and IQ3 grid
  values all fit in 24 bits).
- The IQ3 sign-negate trick (`ones = __mul24(m4, 0x00204081) & 0x01010101; mask = (ones << 8) - ones; (g ^ mask) + ones`)
  is exact only because every byte of `iq3s_grid` is in `[1, 62]` (no zero byte, so no borrow across lanes).
- Change summation order only behind a separate flag (`ATTN_V7=5`, `GDN_SCAN=1`) and quantify the error.
- Verify with **greedy SHA-256 of ≥ 384 tokens** at 10K / 64K / 128K, not just a few logprobs.

## 6. Launch overhead matters as much as kernels

A speculative cycle on a 64-layer hybrid model used to be thousands of launches. What helped, in order:
HIP Graphs (≈ free once nodes are capture-safe), shared rollback indices (−141), conv 4-in-1 super-fusion,
activation cache (−617 packs), fused norms/gates. Anything that allocates or syncs on the host breaks graph capture;
the activation cache therefore uses a pre-allocated arena keyed by device pointer ranges and invalidates overlaps.

## 7. Things that did **not** work

| Idea | Outcome |
|---|---|
| Coalesced transposed K/V staging with `__shfl` for decode attention | 506 → 750 µs (scalar `ds_write_b16` + shuffle cost) — abandoned |
| Packed-weight layouts for IQ4_XS (8 variants, 6 tensors) | best case −1.95 % operator time, no end-to-end gain |
| DPP / interleaved reduction prototypes | evaluated offline ([iq4-columns/reduction](../outputs/iq4-columns/reduction/)); native wave32 reductions were adopted instead |
| Wide drafts (`n_max = 7`) | coding −15…−26 % end to end, copy mixed (+20 % at 64K exact, ≈0 or negative elsewhere) — see §2 |
| `-ub 512` at 128K | missed 4 of 290 coding cases in the quality suite; `-ub 256` kept |
| `mmq_few` / MMQ for 4–8 columns on HIP | bypassed in favour of the custom MatVecs (`MMVQ_MAX_BATCH_SIZE = 8`) |
| `GGML_RDNA3_Q6K_MMQ=1` (`Q6_K -> MMQ` @ `ne11 >= 512`) | `3,266.7 -> 3,184.5 t/s` (−82.2 t/s) on Qwen4; `rocBLAS` beats `Q6_K` MMQ on `gfx1100` |
| `Q5_K -> rocBLAS` (`ne11 > 128`) on Qwen4 | `3,267.4 -> 3,237.1 t/s` (−30.3 t/s); `Q5_K` MMQ (`occupancy=4`) beats `dequant + rocBLAS` |
| Widening `mmq-config-rdna3.cuh` to `I=128, nthreads=256` (`Q5_K` & MoE `J=16`) | `2,798–2,825 t/s` (−442…−469 t/s) on Qwen4; starved CU/tile parallelism across 256 MoE experts |
| `GGML_RDNA3_MMVF_MAX_BS=64` / `TRANSP_MMVF=0` on Qwen4 | `tg64` `86.32 -> 84.95 t/s` / neutral (`3,265.7 t/s`); reverted |
| Target KV `q4_0/q4_0` under Qwen4 MTP | `109.4 -> 106.1 t/s`, MTP acceptance `0.645 -> 0.568`, diverges greedy (`q5_0/q4_0` kept default) |
| Higher power cap | +3–4 % speed for −6 % tokens/J |
| `HSA_ENABLE_SDMA=0` (+ `AMD_DIRECT_DISPATCH=1`) | `119.40 -> 117.99 t/s`, P95 `17.50 -> 19.62 ms`; keep default SDMA + staged pinned H2D |
| `GGML_CUDA_GRAPH_CHUNK_SIZE=0` (1-chunk target graph) | `130.11 -> 107.75 t/s` (`-22.4 t/s`); quadratic ROCclr `hipGraphInstantiate` spike (`263.6 ms` × 2 vs `27 ms` at `CHUNK=512`) |
| `GGML_RDNA3_MMVQ_MMID_MAX=2` (grouped `MMQ` MoE @ `B=4`) | `143.44 -> 119.30 t/s` (`+1.86 ms/step`); 16-row WMMA padding wastes lanes while `mmvq_moe` hits 87–99% STREAM via Infinity Cache |

## 8. KV-cache and VRAM budget (20 GiB card)

`K=q5_0`, `V=q4_0` for target and draft: ~17.8 GiB at 64K, ~18.7 GiB at 128K (19.1 GiB with `n_max = 7`).
There is no room for `f16` KV at 128K. Each extra draft token costs one extra GDN rollback slot per recurrent layer
(≈ 3.15 MB × 48 layers ≈ 0.15 GiB).

## 9. Qwen4-35B-A3B, Shared Scratch Arena & Prefill (`MMQ` vs `rocBLAS`)

- **Share target/drafter compute scratch (`LLAMA_SHARE_DRAFT_SCRATCH=1`):** Target and drafter never execute concurrently during speculative verification/drafting. Ref-counted `vbuffer` sharing in `ggml_gallocr` (`e7c36fa`) saves **174 MiB** on Qwen4 64K MTP and **280–463 MiB** on Qwen3.8 + DFlash2 with 0-ULP bit-exact parity.
- **`Q8_0` prefill belongs on `rocBLAS` above `ne11 = 64` on `gfx1100` (`5691209`):** `Q8_0` `mul_mat_q` uses `occupancy=1` (`vgpr=246`) and took `11.1%` of Qwen4 prefill. Routing `ne11 > 64` to `dequant + rocBLAS` eliminated `Q8_0` MMQ completely and gained **+9.0%** (`ub=512`: `3,267 -> 3,562 t/s`), **+17.7%** (`ub=256`: `2,555 -> 3,007 t/s`), and **+24.5%** (`ub=128`: `1,656 -> 2,062 t/s`), while `ne11 <= 64` stayed faster on MMQ (`1,352` vs `1,345 t/s`).
- **MTP depth & vision:** `n_max = 2` with `--spec-draft-n-ubatch 64` beats `n_max = 3/4` on Qwen4 (`+6.8%` reasoning, `+1.3%` coding); `mmproj-Q8_0.gguf` (`582.4 MiB`, `−275.2 MiB`) enables 64K + MTP + GPU vision (`982 MiB` free).
- **Benchmarking hygiene under `power_dpm_force_performance_level=auto`:** Idle `SCLK` sits at `115 MHz`, causing `-p 512` cold runs to swing `±554 t/s` (`1,928–3,048 t/s`) and making one-time init kernels (`op_repeat` `19.13 ms` vs `0.043 ms` steady-state) look artificially hot. Always warm up the GPU and measure prefill with `-p 2048 -n 64 -r 5` (`±0.6%` variance).

## 10. Wave 12 — PLE Physical RAM Residency & Decode Op-Chain Fusions

- **`--lazy-mode auto` disables RAM residency for Qwen4 PLE:** Because `per_layer_token_embd.weight` is `10.99 GiB` (`> 4 GiB`), `--lazy-mode auto` leaves `99.85%` of shard 2 unresident (`mincore = 0.15%`). On 31 GiB host RAM, `--lazy-mode off` (`mmap`) keeps `100%` of PLE resident (`0.14 MiB` disk reads, `3.2 MB` swap) and reduces the entire CPU PLE split (`libple_probe.so`, HIP Graphs ON) to **`19.3 us/token` (`0.15%`) in decode** and **`0.83 ms` (`0.30%`) in prefill**, eliminating the need for async PLE overlap.
- **`rocBLAS` `F16xF16->F32` on `gfx1100` (`GGML_RDNA3_ROCBLAS_F32_OUT=1`) is a `-27.7%` trap:** Unlike RDNA4/CDNA, `gfx1100` Tensile `CUBLAS_COMPUTE_32F + CUDA_R_32F` kernels drop `pp2048` from `3,548.8` to `2,565.7 t/s`. Keep `F16` output + `convert_unary_cont_vec4`.
- **Fuse small epilogues (`MMVQ_SCALE`, `SHGATE`):** Fusing `hc_*_down_inject * 0.25f` (`GGML_RDNA3_FUSE_MMVQ_SCALE`, `ncols=1..4`) and shared-expert gate `{MUL_MAT(F32,ne01=1), SIGMOID}` (`GGML_RDNA3_FUSE_SHGATE`) removes 160 kernel launches/token with `PARITY_EXACT` (`+2.96%` `tg64 @ d=0`, `+1.95%` `tg64 @ d=58150`).

## 11. Wave 15 — Speculative Pipeline Overhead, ROCclr Graph Cliff & 0-ULP Fusion Rules

- **Always establish unprofiled ground truth before optimizing (`roctracer` distortion):** `roctracer` intercepts non-graph host HIP calls, inflating Wave 14's real unprofiled step time from `16.811 ms` to `38.05 ms` and tripling the apparent inter-kernel AQL gap (`3.15 µs` traced vs `~1.1 µs` real unprofiled on RX 7900 XT). Use lightweight `steady_clock` + non-stalling `hipEventElapsedTime` rings to guide optimization budgets.
- **Stage small H2D inputs + keep greedy verify on GPU:** Coalescing `29` per-step host `SET_ASYNC` calls into `3` pinned `hipHostMalloc` transfers + an in-graph `rdna3_batched_d2d_copy` scatter kernel, adding a 2nd draft `cgraph` slot (`0 -> 128/128` reuse), and computing greedy argmax on-GPU (`3.97 MB -> 16 B` D2H) cut `verify_cpu` from `559 -> 6 µs` and `dft_host_gap` from `584 -> 27 µs` (`-1.33 ms/step`).
- **ROCclr `hipGraphInstantiate` scales quadratically with graph size:** Collapsing a ~6,900-node target graph to 1 chunk (`CHUNK=0`) saves only `39 µs` steady-state while triggering `263.6 ms` instantiation pauses (`-22.4 t/s`). Keep `CHUNK=512` for large graphs (`> 1024` nodes), collapse only small draft graphs (`<= 1024` nodes) to 1 chunk, and update cached graphs in-place on single post-warmup KV-bucket crossings (`0` eager fallbacks).
- **80 MiB Infinity Cache already captures `B=4` MoE expert reuse:** For 40-layer Qwen4 (`256` experts, top-8, `B=4`), a single layer's active experts are only `~35 MB`, fitting inside the RX 7900 XT's 80 MiB Infinity Cache. `mul_mat_vec_q_moe` already sustains `590–678 GB/s` (87–99% practical STREAM), beating WMMA-padded grouped `MMQ` by `1.86 ms/step`.
- **Two rules for 0-ULP bit-exact RDNA3 fusion parity:**
  1. Match `norm.cu`'s **contiguous `float4` per-lane reduction** (`4*lane + 0..3`, then `warp_reduce_sum<32>`, then `(inv * x) * scale`); strided `(lane + 0, 32, 64, 96)` drifts by 1 ULP.
  2. Match `quantize.cu`'s exact `block_q8_1` formula: `d = amax / 127.0f`, `q = roundf(y / d)`, and `ds = make_half2(d, d * warp_reduce_sum<32, true>((int) q))` (not `lrintf(y * (127/amax))` or `sum(y)`), which is critical whenever downstream `Q4_K`/`Q5_K` weights use `ds.y` min-terms.

## 12. Wave 16 — High-Occupancy DPP Mega-Fusions, Graph-Safe Radix Top-K & Zero Rebuilds

- **1024-thread half-warp layout + hardware DPP `warp_reduce_sum<16>` for `Q6_K` mega-fusions:** An initial 64-block × 256-thread `rdna3_hc_up_pre_q6_K` had only 1.5 waves/SIMD32 and ran `13.39 µs` (slower than unfused `9.20 + 3.08 µs`). Upgrading to 64 blocks × 1024 threads (64 half-warps, 2 `Q6_K` rows/half-warp) with hardware DPP `warp_reduce_sum<16>` (`1→2→4→8`) dropped time to **`7.50–7.70 µs`**, saved **5 VGPRs** vs `__shfl_xor_sync` (`VGPR=49`, `0 B` spill), eliminated `20.5 MB/step` of `hc_gate` DRAM roundtrips, and preserved 0-ULP bit-exact parity (`-0.92 ms/step` across 80 HC sublayers).
- **Guard `add_alloc_dep` anti-aliasing edges with `ne[1] <= 8`:** Adding decode-only `add_alloc_dep` edges unconditionally alters 47-token prefill buffer allocation order, flipping downstream FMA paths during prompt evaluation. Restricting `add_alloc_dep` to `ne[1] <= 8` guarantees identical prefill layout and 0-ULP parity.
- **Beware `GGML_ROPE_TYPE_VISION` bit overlap with `MROPE`/`IMROPE`:** `GGML_ROPE_TYPE_VISION` (`24 = 16|8`) shares bit 3 with `GGML_ROPE_TYPE_MROPE` (`8`) and `GGML_ROPE_TYPE_IMROPE` (`40`). Always test `mode == GGML_ROPE_TYPE_VISION` rather than `(mode & GGML_ROPE_TYPE_VISION) != 0` when matching IMRoPE fusion sites.
- **HIP-graph-safe O(N) 4-pass 8-bit MSB radix select replaces `k_argsort_f32_i32`:** Fusing `TOP_K + TOP_K_MASK` into a single block-cooperative radix-select kernel with exact lowest-index stable tie-breaking eliminates all `k_argsort_f32_i32` and `copyBufferRectAligned` dispatches (`-20` launches/step, `VGPR=35`, `1100 B` LDS, `0 B` spill) while remaining 100% HIP-graph capture-safe across arbitrary pool sizes (`N` up to 32K+).
- **Eliminate mid-gen graph rebuilds & server-loop yield jitter (`reb: 3 → 0`):** Raising `n_pad` from `256 → 512` (`kpool_pad 64 → 128`), hashing `GGML_TENSOR_FLAG_OUTPUT` nodes in the last 64 nodes of `ggml_cuda_graph_get_key` (preventing `n_outputs=1` prefill-tail collisions with `n_outputs=4` verify slots), adding a block-level `-INFINITY` early-skip to `lightning_indexer_kernel_qsa_rows` (neutralizing larger padded pools and reducing VGPR `113 → 112`), and skipping the redundant `queue_tasks.yield_to_queue` around `common_speculative_process` achieves `128/128` steady-state graph hits (`0` rebuilds, `0` eager) and cuts `srv_p95` to `0.028 ms`.
- **Qwen4 DFlash2 hidden-state tap & GGUF metadata checklist (`+32 t/s` free):** `RadixArk/Qwen4-35B-A3B-Dflash2` requires **all three** to match SGLang/vLLM training: (1) tap `attn_mix.cur` (`attn_in_next`, NOT `hc_stream_mean(res_hc)`) in `qwen4exp.cpp` (also saves `-25` ops/cyc), (2) `dflash.target_layers = [i + 1 for i in target_layer_ids]` (`[20,24,28,32,36]` = post-QSA layer outputs), and (3) `dflash.attention.causal = true` (matching `config.json`). Fixing all three jumped coding `164.8 → 198.5 t/s`, `d=0` core avg to **`244.15 t/s`** (reasoning **`290.0 t/s`**, `1.064 tok/J`), `63.3K` avg to **`183.16 t/s`** (`+29.1%` vs W15), and `120K` avg to **`166.81 t/s`** (`+72.1%` vs W14, `110 MiB` GTT).
- **`K=3` (`B=4`) beats `K=4` (`B=5`) decisively at long context (`63K`):** While `K=4` tied `K=3` at `d=0`, at `63.3K` context `B=5` falls out of the register-resident `QSAROWS` (`NQ=1..4`) indexer kernel and crosses the `Q6_K` `mmq_few` threshold, adding **`+4.3 ms/step`** (`15.8 → 20.1 ms/step`) and dropping `63.3K` core avg from **`183.16 → 151.66 t/s`**. Always keep `--spec-draft-n-max 3` across 0–128K on RX 7900 XT.

## 13. Wave 17 — Atomic Last-Block Fusion vs. Cooperative Grid Barriers in ROCm 7.x HIP Graphs

- **Atomic last-block beats `hipLaunchCooperativeKernel` decisively inside ROCm 7.x HIP Graphs:**
  - **Atomic last-block (`WS-4c1`, `rdna3_moe_router_topk_256`):** Launching `256` WGs × `256` threads (3 WGs/CU across 84 CUs), each WG writes its logits with `__hip_atomic_store(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)` (`glc` L2 bypass) and atomically increments a pre-allocated counter (`__ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT`). 255 blocks exit immediately; the 256th resets `counter=0`, loads logits via `__hip_atomic_load` (`glc` L2 hit, immune to stale RDNA3 L0), and runs top-8 directly on logits (cancelling the 256-expert softmax denominator $Z$ when `with_norm && norm_bias == 0` so `expf()` only runs on the 8 winners). Result: `9.76 µs` vs `5.12 + 5.84 µs` + dispatch gap, **`-291 µs/step` unprofiled** (`-510 µs` P95), 0-ULP SHA-256 parity, 100% HIP-graph-safe.
  - **Cooperative grid sync (`WS-4a`, `hipLaunchCooperativeKernel` + `cooperative_groups::this_grid().sync()`):** Verified deadlock-free and capturable inside ROCm 7.x HIP Graphs on `gfx1100` (`42` WGPs × `2` active 1024-thr blocks/WGP = `84 >= 64`), **but** ROCclr injects a heavy GWS/CP drain around every cooperative graph node, regressing unprofiled decode by **`+12.5 µs` per launch × 80 = `+1.004 ms/step`**. Never fuse two multi-WG bandwidth-bound stages via `hipLaunchCooperativeKernel` inside an unrolled HIP Graph on RDNA3.
- **Zero-VRAM chunked mapped staging eliminates sync D2H storms (`WS-1`):** Enabling `ggml_cuda_batch_copy_kernel` on HIP with a lazy `16 MiB` `hipHostMallocMapped` chunked stage (and `~hip_batch_copy_stage() = default` to avoid post-ROCm-unload teardown crashes) plus raising the H2D ring slot from `512 KiB → 1 MiB` collapsed `322` sync `CopyDeviceToHost` checkpoint calls (`~204 ms`) to `0` (`12` batched GPU copies, `5.62 ms`, `-121.9 ms` req1 wall) at `0 B` extra VRAM / GTT.
- **Direct PCIe shader reads (`WS-2`) lose to SDMA burst + VRAM scatter on unprofiled timing:** Reading `70 KB + 37 KB` slabs over PCIe via `hipHostMallocMapped | WriteCombined` eliminates `CopyHostToDevice` in `roctracer` (`-7 MiB` VRAM), but costs `+82 µs` GPU active time and `+39 µs` med / `+553 µs` P95 unprofiled. Always gate keep/revert decisions on **unprofiled** `step_total_ms`, not `roctracer` wall time.
- **Single-node defer (`return -1` in `ggml_cuda_try_fuse`) unlocks non-adjacent fusions cleanly:** Combining `add_alloc_dep` (to preserve producer lifetimes across intervening ops) with single-node elision (`return -1`) enabled folding `moe_weighted_reduction` across `shexp` into `shgate+hc_post+norm` (`-39` ops/cyc), deferring QSA `keep=FILL(0)` into `rdna3_indexer_topk_mask` (`-10` ops/cyc), and deferring `Vcur` `FWHT-64` across `Kcur` ops into `rdna3_fwht64_set_rows_q4_0` (`-10` ops/cyc) — all 100% 0-ULP bit-exact.
- **Keep `fattn-vec` gated at `K->ne[1] > 2048`:** Routing `Q->ne[1] <= 4` to `fattn-vec` at short context (`n_kv <= 2048`) eliminated 20 `dequantize_block` launches/step but regressed unprofiled step time by `+224 µs` because RDNA3 WMMA `fattn-mma-f16` outperforms `fattn-vec` at short KV lengths.

## 14. Wave 18 — Eliminating the QSA Long-Context Knee (`d = 0 → 120K`)

- **Nontemporal (`__builtin_nontemporal_load`) `Q5_0` loads protect the 80 MiB Infinity Cache (`WS-18C`):** Replacing `GET_ROWS(Q5_0 → F32)` (`154 MB/step`, `-167…-277 MiB` VRAM) with indirect `Q5_0` dequantization inside `lightning_indexer_kernel_qsa_rows` (`112 → 95 VGPR`, `16 waves/SIMD32`) won by `-32 µs` @ 63K / `-46 µs` @ 120K over L1-cached `Q5_0` loads because bypassing L2/IC keeps downstream MoE/HC weights resident.
- **Keep persistent device metadata strictly O(1) on active sequences (`WS-18D`):** Moving `pool_cells`/`pool_idxs` (`0.64 MiB`) onto the GPU with async delta sync (`ggml_backend_tensor_set_async`, `set_s = 0`) and replacing dense `pool_mask` with a `32 B` analytic `I32 [2,B]` range mask flattened `t_target_inp_ms` from `141 / 265 µs → 10.0 µs` across `0 → 120K`. Always guard invalidation loops in `kpool_layout_update()` against unused empty sequences (`s = 1..63`), otherwise `dirty_all` triggers a full synchronous sync on every step.
- **Replace dense `-INFINITY` mask scatter + `fattn-vec` with compact `kv_rows` + GQA=8 LDS cooperative FA (`WS-18B + WS-18A`):** `fattn-vec` at `K->ne[1] > 2048` wasted `16×` KV head bandwidth (`ncols=2, ncols2=1`), scanned `~94%` of 32-token warps across scattered QSA selections, and hit `256 VGPR` (`6 waves/SIMD32`). Pairing a multi-WG atomic last-block compact Top-K (`29/33 VGPR`, `1,130 → 331 µs`) with a bank-conflict-free `s_k[8][8][32] + s_v[8][8][32]` GQA=8 `Q5_0/Q4_0` sparse FA kernel (`84 VGPR / 0 B spill`, exact FP32 Q·K/P·V, `2.86e-8` vs FP64) collapsed QSA attention from **`3,190 → 468 µs` (`6.8×`)** because the `~1.34 MB` active KV working set across `B=4` shares ~90–95% of pools and fits completely inside L2 + Infinity Cache.
- **Avoid unnecessary LDS sorting when the active working set already fits in L2/IC:** Adding a 66-barrier LDS bitonic sort over the 2,048 emitted `kv_rows` inside `s_last` cost `+225 µs/step` unprofiled (`12.47 → 12.68 ms` @ 120K) with zero L2/DRAM benefit and was reverted.

## 15. Wave 19 — Speculative Acceptance Engineering, Sparse Codebook Post-Training & 20 GiB Serving Limits

- **Zero-copy `ngram-mod` prompt access + `common_speculative_needs_prompt()` fix (`WS-19A`):** `ngram-mod,draft-dflash2` previously failed to pass prompt tokens cleanly or incurred O(N) token-vector copies per step. Returning a direct pointer via `server_tokens::get_text_tokens_ptr()`, fixing `common_speculative_needs_prompt()` for `DFlash2`/`DSpark`/`LiliCorr`, and capping `--spec-ngram-mod-n-max 3` keeps the verify batch at the `B=4` RDNA3 ridge point while pushing `120K` tool-call decode to **`251.1 t/s`** with zero extra step latency.
- **Never apply `AdamW(weight_decay > 0)` to sparse `248K`-row embedding/selector codebooks (`WS-19C`):** During single-GPU ROCm post-training of `DFlash2`, standard `weight_decay=0.01` silently decayed all 248,320 rows of `predecessor_codebook` / `successor_codebook` toward zero — including unseen tokens — regressing short-context acceptance. Setting `weight_decay=0.0` with **sparse-safe L2-SP** (regularizing only active rows against the `v2` anchor) + on-policy chain masking fixed the regression completely (`234.8 t/s` [+16.7, peak `242.0`] @ `120K`, `248.0 t/s` @ `63.3K`, `221.2 t/s` [+16.3, `10/12` wins] on unseen coding-agent transcripts).
- **`DFlash2-Q6_K` (`320 MiB`) beats `Q8_0` (`405 MiB`) at 120K on 20 GiB cards:** `Q8_0` adds `+85 MiB` of draft weights, pushing `120K` context across the 20 GiB RX 7900 XT VRAM cliff into GTT spill, whereas `Q6_K-v3` sits cleanly at `19.98 GiB` / `136 MiB` GTT with virtually identical acceptance.
- **20 GiB `NO_VMM=1` hard wall for multi-agent (`-np 2`) serving:** Under `--fit off` on Linux AMDGPU, exceeding physical VRAM does not gracefully swap — it triggers a GPU reset. With a desktop active, keep peak VRAM **≤ 19.5 GiB**: `-np 2 --kv-unified -c 131072 --cache-ram 8192` is the safe sweet spot for parallel coding subagents on RX 7900 XT (24 GB RX 7900 XTX adds `+4 GiB` headroom).
- **Probabilistic draft sampling at `temp=0.6`:** When serving Qwen4 with its recommended coding sampling preset (`temp=0.6`, `top_p=0.95`, `top_k=20`), `--spec-draft-sampling probabilistic` substantially raises coding acceptance length compared to greedy drafting while preserving exact target distribution sampling.

---

## 7. Waves 21–24 (`GSQ-RCO IQ3_S` MMQ & L0 Cache Findings)

- **`__syncthreads()` flushes L0 (`buffer_gl0_inv`) inside MMQ loops:** On `gfx1100`, every `__syncthreads()` compiles to `s_waitcnt lgkmcnt(0); s_barrier; buffer_gl0_inv`, wiping the 32 KB L0 vector cache 4× per K-tile inside `mul_mat_q` and evicting IQ LUT grids (`iq3s_grid` 2 KB, `iq1s_grid_gpu` 8 KB) and input `y` tiles. Using workgroup `"local"` acquire/release fences + `__builtin_amdgcn_s_barrier()` (`ggml_cuda_mmq_syncthreads_lds()`) eliminates all `buffer_gl0_inv` instructions while preserving LDS ordering.
- **2 KB `iq3s_grid` in 32 KB L0 beats LDS LUT staging:** Preloading `iq3s_grid` / `iq3xxs_grid` into LDS caused 32-way LDS bank conflicts on random table gathers (`+4.6 ms/chunk` prefill, `+65 µs` decode `hw16`). Keeping tables in L0 with register-only `u[0..7]` reuse avoids bank conflicts at `0 B` spill.
- **Paired `k01 += 8` + `#pragma unroll 1` breaks the `vec_dot_q8_0_16` VGPR cliff:** Full 8-iteration unrolling in `ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma` (`IQ1_M`, `IQ2_XS`, `IQ2_S`) pushed `J=16` to `239–248 VGPR` and `101` `ds_load`s. Pairing `k01 += 8` with `float2` `ds_load_b64`, factored `dB`, and `#pragma unroll 1` cut `J=16` VGPRs to **`107–128`** at `0 B` spill.
- **Avoid `threads_per_row = 16` + `occupancy = 4` on IQ3 MMQ:** Doubling tile-load row threads and forcing `occupancy=4` at `J=16` caused control-flow/load inflation (`+32 ms/chunk` on `GSQ`, `+14 ms/chunk` on `UD`) and `J=32` scratch spilling (`84–152 B`). Keep `threads_per_row = 8` and `occupancy = 2`.

---

## 8. Wave 26 (`#94` Prefill WMMA & `#95` Direct HSA AQL `OwnDispatch`)

- **`rocBLAS` beats `MMB` on `Q8_0`/`Q6_K`/`BF16`, while `MMB` beats `MMQ` on `Q4_K`/`Q5_K`/`IQ4_XS` (`gfx1100`):** Enabling `MMB` across all dense types regressed `63K` prefill (`3,107 -> 2,981 t/s`), whereas restricting `MMB` to `Q4_K`/`Q5_K`/`IQ4_XS` (keeping `GGML_RDNA3_MMB_{Q8_0,Q6_K,BF16W}=0`) jumped `63K` prefill to **`3,119.90 t/s`**.
- **COv4 Tensile `kd + 8 == 0` requires loader symbol `kernarg` sizing:** `rocBLAS` Tensile assembly kernels (`Cijk_*`) are Code Object v4 where `kernel_descriptor_t + 8` is `0` while `.kernarg_segment_size` is `128` bytes. `OwnDispatch` must query `HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE` via `hsa_ven_amd_loader` (`std::max(kd_ka, sym_ka)`), apply `KACQ` magic only to COv5 HIP kernels (`kd_ka >= 256 + 8 && ka == kd_ka`), and flush pending SDMA/cross-stream dependencies (`mark_stream_dirty()` + 1×1 fence kernel) before direct AQL submission.
- **Keep `GGML_CUDA_GRAPH_CHUNK_SIZE=512` under `OwnDispatch`:** Even with direct AQL replay, `CHUNK_SIZE=512` (`11.76 ms/step`, `238.68 t/s` `REAL-12`; `279.08 t/s` `120K`) outperforms `CHUNK_SIZE=0` (`12.70 ms/step`, `225.17 t/s` `REAL-12`).
