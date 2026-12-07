# Architecture, Model Pipelines & Kernel Map

This repository targets **skinny-batch (`B = 1..5`) quantized LLM inference with speculative decoding** on **AMD RDNA3 (`gfx1100`, Radeon RX 7900 XT 20 GB)**. Decode sits at the intersection of memory-bandwidth pressure (weight streaming across 84 CUs / 42 WGPs, 756.9 GB/s measured shader read roof), VGPR/LDS occupancy limits (Wave32, 0 B register spill), and AQL kernel-dispatch overhead inside ROCm 7.x HIP Graphs.

Three distinct model architectures are supported across the patch lines, each with dedicated kernels and runtime tuning.

---

## 1. Qwen4-35B-A3B + DFlash2 (`Waves 11–19`, Flagship)

> Complete pre-patched source for Waves 1–19 lives in [**`coutinhomarco/llama.cpp-rdna3`**](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt` branch / `v19-rdna3` tag).

### Model & Speculative Workload
- **Target (`qwen4exp`):** `Qwen4-35B-A3B-UD-IQ3_S` (`~17.5 GiB` GPU weights + `11.3 GiB` host-resident PLE n-gram tables via `--lazy-mode off`).
  - **40 layers:** **30 Gated-DeltaNet (GDN)** recurrent layers + **10 QSA (Query-Sparse Attention)** layers (`indexer_head_size=128`, `indexer_n_head=4`, `head_dim=256`, `2` KV heads, `16` Q heads).
  - **MoE FFN:** 256 routed experts (top-8 active per token) + 1 sigmoid-gated shared expert per layer.
  - **Hyper-Connections (HC):** 4-stream residual highway (`[2048, 4, nt]`) with 80 `hc_down (Q8_0, 8192→260)` + `hc_up (Q6_K, 256→8192)` + `DSV4_HC_PRE` / `DSV4_HC_POST` blocks per pass.
- **Drafter (`DFlash2-Q6_K-v2` / `v3` + optional zero-copy `ngram-mod`):** 5-layer block-diffusion draft model (`causal=true`, `dflash.target_layers=[20,24,28,32,36]` tapping `attn_mix.cur`, trimmed `98,304`-token LM head, `K=3` → target verification batch `B = 4`). Wave 19 adds zero-copy `ngram-mod,draft-dflash2` chaining (`n-match 12, n-min 3, n-max 3`) and on-policy post-training (`Q6_K-v3`).
- **KV Cache:** `K = q5_0`, `V = q4_0` (`19.39 GiB` @ 64K / `19.98 GiB` @ 128K with `~136 MiB` GTT, zero spill).

### Per-Cycle Execution Flow (`11.90 / 12.23 / 12.26 ms/step` across `0K / 63.3K / 120K` after Waves 18–19)

```mermaid
flowchart LR
  H2D["Pinned H2D Stage (1 MiB)<br/>+ In-Graph Batched D2D Scatter"] --> T
  subgraph T["Target Verify Graph (B=4, CHUNK=512, 10.47 ms GPU)"]
    direction TB
    HC1["HC Pre-MLP (80x/step)<br/>hc_down Q8_0 + 1024-thr DPP hc_up Q6_K"] --> MIX
    MIX["30x GDN (conv_prep + scan + norm_mmq_q8)<br/>10x QSA (indirect NT Q5_0 indexer + compact TopK + GQA8 sparse FA)"] --> MOE
    MOE["40x MoE (256-WG atomic Router+TopK<br/>+ MoE GLU/Down + deferred Red+ShGate+HC_POST)"] --> ARG["LM Head + 2-Stage GPU Argmax<br/>(3.97 MB -> 16 B D2H)"]
  end
  T --> DFT["DFlash2-Q6_K-v2/v3 (+ zero-copy ngram-mod)<br/>KV Update + 5L conv_k2+norm+q8 + TopK Pack"]
```

### Wave 17 Component Breakdown (Unprofiled, `d=0` `coding`, `K=3`)

| Stage | Unprofiled Median | Dispatches / Cycle | Primary Custom Kernels |
|---|---:|---:|---|
| Target Verify GPU (`t_target_gpu_ms`) | `10.470 ms` | `~916` | `rdna3_moe_router_topk_256`, `rdna3_mul_mat_vec_q_moe_glu_q8`, `rdna3_hc_down_scale_silu_q8_0`, `rdna3_hc_up_pre_q6_K`, `rdna3_shgate_hc_post_rms_norm_mul_q8_2048`, `rdna3_gdn_conv_prep_silu_l2norm_128`, `rdna3_gdn_norm_sigmoid_mmq_q8_128`, `lightning_indexer_kernel_qsa_rows`, `rdna3_indexer_topk_mask_kernel`, `rdna3_rms_norm_mul_rope_fwht256_f32`, `rdna3_fwht64_set_rows_q4_0` |
| Draft KV + Forward (`t_draft_*_gpu_ms`) | `1.097 ms` | `~142` | `rdna3_dflash2_conv_k2_add_rms_mul_q8_2048`, `rdna3_dflash2_post_topk_pack_q6k`, 2-stage block Top-K, `VocabTrim=98304` |
| Host / Prep / Inter-Stage Overhead | `~0.30 ms` | — | 32-slot LRU HIP Graph cache (`0` eager, `0` rebuilds), 2-stage GPU argmax, pinned H2D staging |
| Context Checkpoints (post-prefill) | `5.62 ms` GPU *(off hot path)* | `12` batched *(was `322` D2H)* | `ggml_cuda_batch_copy_kernel` with zero-VRAM `16 MiB` `hipHostMallocMapped` chunked staging |

### Source Map (Qwen4 Waves 11–19 in [`llama.cpp-rdna3`](https://github.com/coutinhomarco/llama.cpp-rdna3))

| Area | Files |
|---|---|
| Graph fusion matching & `add_alloc_dep` lifetimes | `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu` |
| MoE Router+TopK & weighted reduction | `ggml/src/ggml-cuda/topk-moe.cu`, `ggml/src/ggml-cuda/topk-moe.cuh`, `ggml/src/ggml-cuda/fusion.cu` |
| HC Pre-MLP (`Q8_0` / DPP `Q6_K`), batched MMVQ, IQ2/IQ3 sign-neg | `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/mmvq.cuh`, `ggml/src/ggml-cuda/vecdotq.cuh` |
| QSA indirect NT `Q5_0` indexer, multi-WG compact Top-K, GQA=8 sparse FA, K/V RoPE+FWHT+set_rows | `ggml/src/ggml-cuda/lightning-indexer.cu`, `ggml/src/ggml-cuda/top-k-mask.cu`, `ggml/src/ggml-cuda/fattn-qsa-gqa8.cuh`, `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/rope.cu` |
| Persistent device kpool metadata & analytic range mask | `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-memory.h`, `src/llama-context.cpp`, `src/models/qwen4exp.cpp` |
| GDN conv-prep / decay gates / MMQ-Q8 norm | `ggml/src/ggml-cuda/ssm-conv.cu`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cuda/mmq-few.cu` |
| Draft `conv_k2+add+norm+q8`, activation cache, checkpoints | `ggml/src/ggml-cuda/unary.cu`, `ggml/src/ggml-cuda/norm.cu`, `ggml/src/ggml-cuda/batch-copy.cu`, `ggml/src/ggml-cuda/common.cuh` |
| `qwen4exp` `attn_mix.cur` tap, shared scratch, speculative loop | `src/models/qwen4exp.cpp`, `src/llama-context.cpp`, `common/speculative.{h,cpp}`, `tools/server/server-context.cpp` |

---

## 2. Qwen3.8-27B + DFlash2 (`Phase 0 & Waves 1–10`)

### Model & Speculative Workload
- **Target:** `Qwen3.8-27B-UD-IQ4_XS` (`IQ4_XS` / `IQ3_S` / `IQ3_XXS` / `Q4_K` / `Q5_K` mix; `Q5_K` LM head `248,320 × 5,120 ≈ 874 MB`).
  - **64 layers:** **48 GDN** recurrent layers + **16 full-attention** layers (`d_model=5120`, `d_ff=17408`, GQA `24` Q / `4` KV heads).
- **Speculation:** `DFlash2-Q4_K_M` (`n_max=4`, target verification `cols = 5`), optionally chained with `--spec-type ngram-mod,draft-dflash` in Wave 10.
- **KV Cache:** `K = q5_0`, `V = q4_0` (`18.21 GiB` @ 64K / `19.32 GiB` @ 128K).

### Per-Cycle Execution Flow (`~36 ms` @ 10K, `~45 ms` @ 128K in Wave 8B → `119.9 t/s` @ 64K / `103.7 t/s` @ 128K in Wave 10)

```mermaid
flowchart LR
  D["DFlash2 (+ ngram-mod)<br/>block proposal (n_max=4)"] --> T
  subgraph T["Target Forward (cols=5)"]
    direction TB
    G["48x GDN Layer<br/>conv_super + w32 scan + gates + out_q8"] --> F
    A["16x Attention Layer<br/>qk_fuse + KV quant + attention_v7 (Zero-V-Load)"] --> F
    F["64x Dense FFN (57/64 fused SwiGLU)<br/>decode-once Q4K/Q5K/Q6K/IQ3 + IQ4_XS panel"] --> H["LM Head Q5_K<br/>(705 GB/s, 93% peak)"]
  end
  T --> V["Verify / Accept<br/>Shared Rollback Slots"]
```

### Time Share & Source Map (Waves 1–10 Consolidated Patch over `e6d624b9a`)

| Bucket | Share (Wave 8B) | Primary Kernels / Files |
|---|---:|---|
| Quantized MatVecs (FFN, projections, LM head) | `55–65%` | `ggml/src/ggml-cuda/mmvq.cu`, `decode-once.cuh`, `panel.cuh`, `swiglu.cuh`, `rowwave.cuh` (`70–94%` of 756.9 GB/s roof) |
| Decode & Prefill Attention (16 layers) | `10% @10K → 30% @128K` | `ggml/src/ggml-hip/rdna3/decode.hip`, `decode-v7.cuh` (`ATTN_V7=5/7` Zero-V-Load tile skip), `prefill.cuh`, `tile-prefill.cuh`, `ordered-merge.cuh` |
| GDN Recurrent Scan (48 layers) | `~5%` | `gated_delta_net_rdna3_w32`, direct state access (`-144 MB/step`), `conv-super.cuh`, `gdn-ab.cuh`, `gdn-out.cuh` |
| Fused Norms / Quantize / Rollback | `~10%` | `add-rms.cuh`, `qk-fuse.cuh`, `attn-fuse.cuh`, `glu-q8.cuh`, `kpanel-emit.cuh`, `src/llama-graph.cpp` (`LLAMA_SHARE_RS_SLOTS`) |

---

## 3. Inkling-2-Mini + `dspark` (`Wave 9` Port)

- **Target (`inkling2_loop`):** `Inkling-2-Mini-UD-Q3_K_XL`, hybrid NVFP4 MoE architecture ported over upstream `441d04598` with custom attention kernels and `ngram-mod,draft-dflash` (`dspark`) speculative decoding (`185.4 t/s` exact copy, `186.9 t/s` warm coding, 100% bit-exact).
- **Routing & Hardware Findings:** Profiled `22.12 / 40` unique experts per verification step (`1.80×` theoretical weight reuse) and `85.0%` GPU active time across `3,001` HIP Graph launches. Dynamic `rpb=2` grouped NVFP4 regressed ~4× due to VGPR scratch spills from runtime-indexed accumulators and was reverted; see [outputs/inkling2-mini/README.md](../outputs/inkling2-mini/README.md) and [outputs/runtime-speculative-optimization/README.md](../outputs/runtime-speculative-optimization/README.md).

---

## 4. Shared RDNA3 (`gfx1100`) Design Principles

1. **Quantize activations once, reuse across sibling consumers:** `rdna3_act_cache` maps FP32 activation pointers to `Q8_1`, `Q8_1_EXACT`, `MMQ-WMMA`, and `Q8KPanel32` layouts emitted inline by upstream producers (`RMSNorm`, `SwiGLU`, `HC_PRE`, `HC_POST`, `GDN_OUT`). Safe across HIP Graph replays via address-range invalidation.
2. **Decode weights once across all speculative columns (`B = 4..5`):** Unpack block scales and quantization grids outside the column loop, using full-rate FP32 FMA with fixed reduction order for 0-ULP parity.
3. **Zero-spill Wave32 occupancy & hardware DPP:** Target `≤ 64` VGPRs (`0 B` private segment) and replace cross-lane `__shfl_xor` with Wave32 hardware DPP (`warp_reduce_sum<16>`) where half-warp reductions apply (e.g., `rdna3_hc_up_pre_q6_K`).
4. **Atomic last-block over cooperative grid barriers in HIP Graphs:** For multi-WG → single-WG reductions (`rdna3_moe_router_topk_256`), use `glc`-coherent stores + an `ACQ_REL` atomic counter so 255 WGs exit immediately with zero CP drain. Avoid `hipLaunchCooperativeKernel` inside unrolled ROCm 7.x HIP Graphs (`+12.5 µs`/site GWS drain tax).
5. **Preserve allocator anti-aliasing with `add_alloc_dep`:** Multi-op and deferred fusions register explicit `add_alloc_dep` edges in `ggml_backend_cuda_graph_optimize` (guarded to decode `ne[1] <= 8` where prefill layout must stay untouched) so `ggml_gallocr` never aliases live producer buffers.
6. **Chunk large HIP Graphs (`CHUNK=512`), collapse small draft graphs:** Avoids quadratic ROCclr `hipGraphInstantiate` pauses (`263.6 ms` at `CHUNK=0`) while keeping steady-state graph reuse at `128/128` (`0` eager, `0` rebuilds).
