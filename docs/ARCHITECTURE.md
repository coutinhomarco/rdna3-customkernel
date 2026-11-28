# Where the time goes: model, pipeline and kernel map

## The workload

- **Target**: Qwen3.8-27B (`UD-IQ4_XS` mix: mostly IQ4_XS with IQ3_S / IQ3_XXS FFN layers, Q4_K/Q5_K for some
  projections and a Q5_K LM head of 248 320 × 5 120 ≈ 874 MB). Hybrid architecture: **48 Gated-DeltaNet (GDN)
  recurrent layers + 16 full-attention layers**, hidden size 5 120, FFN 17 408, GQA with 24 query / 4 KV heads.
- **Speculation**: a **DFlash2** block-diffusion draft model (`Q4_K_M`) proposes a block of tokens; the target
  verifies them in a single forward pass of `cols = n_draft + 1` tokens. With `--spec-draft-n-max 4` that is
  `cols = 5`; every target MatVec reads its weights **once** for all 5 columns.
- **KV cache**: `K = q5_0`, `V = q4_0` for both target and draft (≈ 18–19 GiB total VRAM at 128K on a 20 GiB card).
- **Backend**: llama.cpp HIP backend (`GGML_HIP=ON`, `gfx1100`), HIP Graphs on.

Decode is therefore a **skinny-batch (4–5 column) quantized GEMV problem**: memory-bandwidth-bound if the kernel
is good, but with enough dot-product work per weight byte that VALU, VGPR pressure and launch overhead all matter.

## One decode cycle (≈ 36 ms at 10K, ≈ 45 ms at 128K after Wave 8B)

```mermaid
flowchart LR
  D[DFlash2 draft<br/>block proposal] --> T
  subgraph T[Target forward, cols = 5]
    direction TB
    G[48 x GDN layer<br/>conv + scan + gates + out-proj] --> F
    A[16 x attention layer<br/>QK-norm/RoPE + KV quant + flash-decode] --> F
    F[64 x FFN<br/>gate/up + SwiGLU + down] --> H[LM head Q5_K<br/>874 MB]
  end
  T --> V[verify / accept<br/>rollback GDN state]
```

Approximate share of GPU time per cycle after Wave 8B (from the 64K/128K event traces in
[`outputs/wave8b-fusions`](../outputs/wave8b-fusions/) and [`outputs/wave9-wide-draft`](../outputs/wave9-wide-draft/)):

| Bucket | Share | Main kernels |
|---|---:|---|
| Quantized MatVecs (FFN, projections, LM head) | ~55–65 % | `fused_swiglu_split_v8`, `act_panel::dot_v8/dot_pf`, `rdna_decode_once::project_*_panel`, `rowwave::project` |
| Decode attention (16 layers; grows with context) | 10 % @10K → ~30 % @128K | `attention_v7_d4` + split merge |
| GDN recurrent scan (48 layers) | ~5 % | `gated_delta_net_rdna3_w32` |
| Fused norms / quantize / gates / conv | ~10 % | `add_weighted_rms`, `gdn_out_norm_silu_q8`, `gdn_conv_super_kernel`, `qk_fuse` |
| Copies, scatters, sampling, draft | rest | — |

At the best kernels reach **70–94 % of the 756.9 GB/s measured shader read bandwidth** (`LM head Q5_K`: 705 GB/s,
`IQ4_XS SwiGLU`: 673 GB/s), so remaining MatVec headroom is small; see [RDNA3_LESSONS.md](RDNA3_LESSONS.md).

## Source map (inside the patched llama.cpp tree)

| Area | Files |
|---|---|
| Dispatch & fusion graph matching | `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_try_fuse`, `can_fuse`, activation cache plumbing) |
| Quantized MatVec entry points | `ggml/src/ggml-cuda/mmvq.cu` (`rowwave`, `act_panel`, `iq3_s_panel`, `k_panel`, `gdn_ab`) |
| Norm / residual fusions | `ggml/src/ggml-cuda/norm.cu`, `ssm-conv.cu`, `fwht.cu`, `concat.cu`, `fattn.cu` |
| Decode & prefill attention | `ggml/src/ggml-hip/rdna3/decode.hip`, `decode-v7.cuh`, `prefill.cuh`, `tile-prefill.cuh`, `ordered-merge.cuh` |
| MatVec kernels | `rowwave.cuh`, `decode-once.cuh` (Q4_K/Q5_K/Q6_K/IQ3), `panel.cuh` (IQ4_XS), `swiglu.cuh` |
| Fusion kernels | `add-rms.cuh`, `rms-wave.cuh`, `conv-norm.cuh`, `conv-super.cuh`, `qk-fuse.cuh`, `attn-fuse.cuh`, `gdn-ab.cuh`, `gdn-out.cuh`, `glu-q8.cuh`, `softplus-gate.cuh`, `kpanel-emit.cuh` |
| Rollback slot sharing | `src/llama-graph.cpp`, `src/llama-graph.h`|

## Key design ideas

1. **Quantize activations once, reuse everywhere.** A graph-wide `rdna3_act_cache` maps an FP32 activation buffer
   to its Q8_1 / IQ4 / Q8K-panel representations; producers (RMSNorm, GLU, attention-out…) emit them inline so no
   standalone pack kernel runs (617 → 0 launches per cycle in Wave 6). The cache is valid across HIP-Graph replays.
2. **Decode weights once, apply to all columns.** K-quant and IQ3 MatVecs unpack scales/grids outside the
   `cols` loop and use full-rate `__mul24`/FP32 FMA with fixed operand order to stay 0-ULP.
3. **Wave32-coalesced activation panels.** `Q8KPanel32` / `IQ4_XS panel` layouts turn 36-byte scattered
   `block_q8_1` loads into two 16-byte `global_load_b128` per column.
4. **Fuse everything between two MatVecs.** Add+RMS+quant, conv+SiLU+QK-norm, GDN-out+gate+quant, SwiGLU+quant…
5. **Kill launch overhead structurally.** Shared rollback indices, 4-in-1 conv super-fusion and HIP Graphs take a
   cycle from thousands of tiny launches to a few hundred.
6. **Attention: register-resident Q, 16 waves, split-K.** Wave 7 removed query LDS entirely and uses a race-free
   512-thread split mask; Wave 8B adds non-temporal KV loads and wave-quantized tile size.
