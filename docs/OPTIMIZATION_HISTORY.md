# Optimization history

![Complete RX 7900 XT Journey from Literal Stock ROCm/HIP through Wave 16 + DFlash2 Tap Fix](full_journey_from_stock_hip.png)

Chronological summary of the experiment waves. The work **before** the waves (Vulkan baseline, HIP v1–v3.2, attention/prefill/projection screens, rejected ideas) is in [EARLY_EXPERIMENTS.md](EARLY_EXPERIMENTS.md); Phase 0 used different prompts, so its tables are not comparable with the wave tables below. Numbers are decode tok/s on the same workstation (RX 7900 XT,
ROCm 7.2.4, HIP Graphs on, greedy, `n_predict=384`, K=q5_0/V=q4_0, DFlash2 `n_max=4`) unless noted. Each wave links
to its full write-up with raw JSON and patches. The original, even more granular log is
[LEGACY_CHANGELOG.md](LEGACY_CHANGELOG.md).

## Stack of gains at 123K tokens of context (exact-copy workload, 306/306 draft acceptance)

| Build | tok/s | Δ vs previous | vs stock HIP | vs stock Vulkan |
|---|---:|---:|---:|---:|
| Stock llama.cpp `e6d624b9a`, Vulkan | 57.60 | — | 1.15× | 1.00× |
| Stock llama.cpp `e6d624b9a`, HIP | 50.22 | — | 1.00× | 0.87× |
| Context-tuned v2 + attention + concat + shared-slots | 89.76 | — | 1.79× | 1.56× |
| **Wave 6** (decode-once MatVecs, Q8KPanel32) | 98.25 | +9.5 % | 1.96× | 1.71× |
| **Wave 7** (zero-LDS 16-wave decode attention) | 106.83 | +8.7 % | 2.13× | 1.85× |
| **Wave 8A** (IQ3 LDS+panel, 57/64 SwiGLU, GDN scan) | 108.41 | +1.5 % | 2.16× | 1.88× |
| **Wave 8B** (mixed SwiGLU, `dot_v8`, NT attention) | **109.37** | +0.9 % | **2.18×** | **1.90×** |

Cold prefill of 123K tokens: stock Vulkan 329 tok/s, stock HIP 429 tok/s, this repo ≈ 620 tok/s.

## Waves

| Wave | Theme | Highlights | Write-up |
|---|---|---|---|
| **Phase 0** (before the waves) | Vulkan → native HIP | Vulkan flash-attention patch (TTFT 437→249 s @128K); HIP decode attention v1→v3.2 (64K coding 59.9 → 80.6 tok/s, 128K 44.8 → 72.7); tiled prefill (64K 448→764 tok/s); IQ4_XS panel + fused SwiGLU; shared rollback slots; adaptive draft width; plus ~12 rejected screens | **[EARLY_EXPERIMENTS.md](EARLY_EXPERIMENTS.md)** |
| 1–5 | Fusion + activation cache | HIP-Graph-safe Q8_1/IQ4 panel cache, fused Add+RMS+Quant, GDN α/β, GDN-out, direct-read GDN state (−144 MB/step), 4-in-1 conv super-fusion, QK-norm+mRoPE+FWHT. **+6–8 %** decode, bit-exact | [wave1-5-fusions](../outputs/wave1-5-fusions/README.md) |
| 6 | Quantized MatVecs | Decode-once Q4_K/Q5_K/Q6_K/IQ3 kernels (b128 header loads, `__mul24`), inline `Q8KPanel32`, pipelined `down_proj`. LM head reaches **705 GB/s (93 %)**. **+10–13 %** decode, bit-exact | [wave6-matvec](../outputs/wave6-matvec/README.md) |
| 7 | Long-context attention | No query LDS, 16-wave Q·Kᵀ, `exp2f` softmax, transposed V loads (113 VGPR, 0 spills). **−37 % @58K / −29 % @121K** isolated; partial-tail prefill +9–14 % | [wave7-attention](../outputs/wave7-attention/README.md) |
| 8A | FFN & GDN | IQ3_S LDS grid + 4-op branchless sign trick (−32 %), IQ4_XS SwiGLU at 673 GB/s, split-wave SwiGLU for 9 quant pairs, Wave32 GDN scan (−40 %) | [wave8a-fusions](../outputs/wave8a-fusions/README.md) |
| 8B | Mixed layers & attention loads | Unblocked 18 mixed SwiGLU layers (57/64 fused), `dot_v8` for 129 k=5120 MatVecs, non-temporal KV loads | [wave8b-fusions](../outputs/wave8b-fusions/README.md) |
| 9 | Wide drafts (`cols = 7 \| 8`) | All kernels extended to 7/8 columns with 0 spills; DFlash2 native block (n_max 7) gives +29 % / +55 % tokens per cycle **but cycles cost +56–62 %** → net loss. `n_max = 4` stays optimal on this GPU | [wave9-wide-draft](../outputs/wave9-wide-draft/README.md) |
| 10 | Attention tile-skip + DFlash2 trim | Zero-V-Load tile skipping (`ATTN_V7=6/7`), DFlash2 `VocabTrim=98304`, Anchor-Column Skip, `ngram-mod,draft-dflash` chaining, PR #33373 replay fix. **+46.1% @ 64K** / **+49.9% @ 128K** coding | [wave10-vskip-vocabtrim](../outputs/wave10-vskip-vocabtrim/README.md) |
| 11 | Qwen4 VRAM, MTP & Prefill | Shared target/draft scratch arena (`e7c36fa`, −174…−463 MiB), `mmproj-Q8_0.gguf` GPU vision, MTP `nmax=2` & `dub=64`, HIP prefill profiling, `Q8_0 -> rocBLAS` (`ne11 > 64`, `5691209`, **+9.0%–24.5%** prefill) | [wave11-vram-speculative](../outputs/wave11-vram-speculative/README.md) |
| 12 | Qwen4 PLE Residency, Fusions & Strata Tuning | `--lazy-mode off` (`100%` PLE RAM), `GGML_RDNA3_FUSE_MMVQ_SCALE` (`+1.95%` `tg64 @ 58K`), `GGML_RDNA3_FUSE_SHGATE` (`+2.96%` `tg64 @ d=0`), Strata `rocBLAS` 44-shape Tensile tuning (`3cf081f`, **`+3.74%`** `pp2048` to `3,638 t/s`), Strata `QSAROWS` (`4336253`, **`+1.63%`** `tg64 @ 58K`) | [wave12-qwen4-ple-fusions](../outputs/wave12-qwen4-ple-fusions/README.md) |
| 13 | Roofline Convergence & DFlash2 Fusions | `DFLASH2_SKIP_ANCHOR`, `FUSE_DFLASH2_CONV`, `FUSE_SHGATE_FULL`, `MMVQ_B4_WIDE`, `FUSE_FILL_REPEAT`, `FUSE_MMVQ_SCALE=0`, `CHUNK=512`. Reached `128.74 t/s` (`d=0`), `104.58 t/s` (`62.8K`), `94.34 t/s` (`120K`), zero GTT spill | [wave12-qwen4-ple-fusions](../outputs/wave12-qwen4-ple-fusions/README.md) |
| 14 | v2.0 Framework, Batched MMVQ, Fast HIP IQ2/IQ3 & VocabTrim | Modular 21-file v2.0 skill + 5 corrected mathematical toolbox scripts; 5-op zero-carry HIP `IQ2_S`/`IQ3_S` sign negation; batched weight-reuse `Q6_K`/`Q8_0` MMVQ (0-ULP bit-exact `fmaf`); DFlash2 `VocabTrim=98304`; opt-in `--ngram` (`+45.5%` edit/copy). **`133.72 t/s` (`d=0`, +3.87%)**, **`107.77 t/s` (`62.8K`, +3.05%)**, **`96.94 t/s` (`120K`, +2.76%)**, **`3,758 t/s` `pp2048`**, 9/9 bit-exact SHA-256 (`t=7.33`, `d=2.44`), +6–10% `tok/J` | [wave14-v2-framework](../outputs/wave14-v2-framework/README.md) |
| 15 | Speculative Pipeline Latency Reduction (Phases 0–4) | Compile-gated unprofiled 7-phase trace; 4-slot pinned H2D staging + `rdna3_batched_d2d_copy` (`29→3` copies); 2-slot draft `cgraph` cache (`0→128/128` reuse); 2-stage `float4` GPU greedy argmax (`3.97 MB→16 B` D2H); 32-slot LRU graph cache (`0` eager fallbacks); 8 bit-exact RDNA3 fusions (HC `scale+silu+Q8`, `concat_dim1_vec4`, GDN conv/gates/norm-sigmoid-Q8, QSA FWHT-64+gate+Q8 & RoPE+FWHT-256, 2-stage block Top-K, `SWIGLU+Q8_1`). Step **`16.811→14.013 ms`** (`-16.6%`), **`-403` launches/cyc**, coding **`119.40→143.61 t/s`**, 64K core avg **`163.35 t/s`**, 63K avg **`141.82 t/s`** (`3,167 t/s` prefill), 100% bit-exact SHA-256 (`2fb4d6351d631be0`), `72–80 MiB` GTT | [wave15-spec-latency-reduction](../outputs/wave15-spec-latency-reduction/README.md) |
| 16 | Kernel Fusion, Dispatch Reduction (4A–4F) & DFlash2 Tap/v2 Fix | 6 flag-gated fusion packages (`GGML_RDNA3_*`): Draft Q8/tail (`-54`), GDN MMQ-WMMA Q8 + conv-prep (`-240`), MoE Q8 + shared-expert gate+HC_POST (`-200`), 80× HC Pre-MLP (`Q8_0` down + 1024-thr DPP `Q6_K` up-pre `-20.5 MB/step`) + `HC_POST+RMSNorm+Q8` (`-233`, `-0.92 ms`), QSA prep + O(N) HIP-graph-safe radix-select Top-K mask (`-120`, `0` `k_argsort`), KV-pad `512` + `OUTPUT` graph key hash + `-INFINITY` skip + yield elimination (`reb 3→0`), **plus** Qwen4 DFlash2 `attn_mix.cur` tap (`eaafcf9a9`, `-25` ops/cyc) & GGUF v2 (`causal=true`, `target_layers=[20,24,28,32,36]`). **`-872` launches/cyc** (`2,056→1,184`), step **`14.68→12.27 ms`**, `d=0` core avg **`244.15 t/s`** (coding `198.5`, reasoning **`290.0`**, `1.06 tok/J`), **`63.3K` `183.16 t/s`** (`+29.1%` vs W15), **`120K` `166.81 t/s`** (`+72.1%` vs W14, `2,890 t/s` prefill, `110 MiB` GTT), `0 B` spill across 124 kernel variants | [wave16-kernel-fusion-dispatch-reduction](../outputs/wave16-kernel-fusion-dispatch-reduction/README.md) |
| 17 | Checkpoint Batching & Deep Kernel Fusions (WS-1 → WS-4) | Zero-VRAM chunked `hipHostMallocMapped` checkpoint `batch_copy_kernel` + 1 MiB H2D staging (`322→0` sync D2H, `-122 ms` req1); opt-in `MAPPED_H2D=0` (rejected default: `+39/+553 µs` PCIe shader read vs SDMA); `dflash2` `conv_k2+add+norm+q8` (`-18`, `-47 µs` draft fwd); 256-WG atomic last-block MoE Router+TopK with partition-function cancellation (`-40`, `-291 µs/step`); deferred `moe_weighted_reduction` folded into `shgate+hc_post+norm` (`-39`, `-63 µs`); QSA `keep`-fill defer + `K` `rope+fwht256+set_rows_q5_0` + `V` `fwht64+set_rows_q4_0` (`-30`, `-59 µs`); empirically rejected `fattn-vec` short (`+224 µs`) and cooperative `HC_DOWN_UP` (`+1.004 ms` ROCclr GWS/CP drain). **`-127` launches/cyc** (`1,185→1,058`, `-57.0%` vs W14), step **`12.27→11.87 ms`**, `d=0` core avg **`254.45 t/s`** (coding `203.6` / `209.8` @ 320t, reasoning **`294.9`** = **4.47× Stock HIP**), **`63.3K` `187.49 t/s`** (`15.42 ms`, `3,019 t/s` pp), **`120K` `171.10 t/s`** (`16.71 ms`, `80 MiB` GTT), 100% 0-ULP SHA-256 parity, `0 B` spill | [wave17-ws1-ws4-fusions](../outputs/wave17-ws1-ws4-fusions/README.md) |

## Side studies

| Topic | Result | Link |
|---|---|---|
| Power / memory clock / undervolt (LACT) | 253 W + 1 275–1 300 MHz mem + −50 mV: best tokens/J; 282 W cap +3–4 % speed for −6 % efficiency | [hardware-tuning](../outputs/hardware-tuning/README.md) |
| vLLM + Octave KV comparison | 189 prompt / 9.3 coding tok/s at 64K on 20 GB | [vllm-octave](../outputs/vllm-octave/README.md) |
| IQ4_XS weight layouts / wave assignments | Integrated kernel won; repacking gave ≤ 2 % | [iq4-layout](../outputs/iq4-layout/README.md), [iq4-columns](../outputs/iq4-columns/README.md) |
| Adaptive draft width | +10.7–11.8 % on exact copy | [draft-width](../outputs/draft-width/README.md) |
| GPU profiles per version | kernel-family breakdowns | [gpu-profile](../outputs/gpu-profile/README.md) |
| Qwen4-35B-A3B (`UD-IQ3_S`) HIP prefill profile & MMQ | `Q8_0 -> rocBLAS` (+9.0%–24.5%), rejected MMQ/MMVF screens | [profiling_opt_report](../outputs/wave11-vram-speculative/profiling_opt_report.md) |
