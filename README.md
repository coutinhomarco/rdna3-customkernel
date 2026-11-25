# RX 7900 XT kernels for llama.cpp

This repository contains the Vulkan prefill and native HIP decode experiments for Qwen3.8-27B UD-IQ4_XS on an AMD Radeon RX 7900 XT. The source patches target llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Measurements use a Q4_K_M DFlash2 draft, Q5_0 keys and Q4_0 values.

| Context window | HIP v3.1 identical-answer output | HIP v3.1 coding output | HIP v3.1 fresh input | Tuned Vulkan fresh input |
|---|---:|---:|---:|---:|
| 64K | 93.7 tok/s | 80.6 tok/s | 560.7 tok/s | 644.2 tok/s |
| 128K | 81.5 tok/s | 72.7 tok/s | 404.2 tok/s | 535.0 tok/s |

HIP v3.1 passed 290 hidden coding cases and eight thinking-enabled structured-answer tasks at each window. All four coding answers and all five reported token probabilities at 192 positions per window matched v3. With thinking disabled, both builds passed 0/8 structured-answer tasks at 64K and 1/8 at 128K. [v3.1 performance and quality](outputs/rdna3-decode-v3.1/README.md) · [v3 release](outputs/rdna3-decode-v3/README.md) · [Vulkan prefill experiments](outputs/vulkan-fast-128/README.md)

## Run the saved HIP build

On the original workstation, extract the packaged HIP runtime and invoke the launcher. The launcher expects the installed fast-128 model profile, ROCm and jemalloc. Other installations can build the source and supply their own model arguments. The model weights are supplied separately.

```sh
cd outputs
sha256sum -c rdna3-decode-v3.1.sha256
tar --zstd -xf rdna3-decode-v3.1.tar.zst
./rdna3-decode-v3.1/fast-128 --ctx-size 131072
```

Use `65536` for the 64K window. Earlier releases and their checksums remain available. [HIP v2 results](outputs/rdna3-decode-v2/README.md) [HIP v1 results](outputs/rdna3-decode/README.md) · [Original fast-128 profile](outputs/fast-128-results.md)

## Further kernel experiments

The combined HIP build processed fresh 63,200- and 128,000-token prompts at 724.4 and 559.4 tok/s, respectively. It passed 290 coding cases at each window. [Combined build, benchmark and answer quality](outputs/context-tuned/README.md)

Multi-row HIP weight projections improved end-to-end generation at both window sizes. [Projection experiments](outputs/weight-projections/README.md)

Eight packed IQ4_XS weight kernels were tested on six model tensors. The fastest reduced their combined operator time by 1.95%. A separate HIP kernel for the DFlash2 vocabulary selector reduced its five-row top-16 operation from 119.2 to 67.5 µs. The 64K and 128K serving tests found no meaningful improvement in answer speed. HIP v3 retains the v2 vocabulary selector. [Weight layouts](outputs/iq4-layout/README.md) · [Vocabulary selection](outputs/draft-selection/README.md)

The [HIP GPU profile](outputs/gpu-profile/README.md) breaks the 64K generation trace down by kernel family and weight format. [Adaptive draft width](outputs/draft-width/README.md) improved exact-copy throughput by 10.7–11.8% across the two windows, with smaller and mixed effects on coding speed.

With thinking enabled, both v2 and v3 passed all eight structured-answer tasks at each context size. [Matched answer-quality evaluation](outputs/answer-quality/README.md)

[Fused HIP prompt attention](outputs/hip-prefill/README.md) reached 629.8 input tok/s at 64K and 488.7 at 128K. Its 64K reasoning and 128K coding regressions keep it experimental. The subsequent 32-key tiled kernel reached 720.4 and 584.8 input tok/s on the 63,200- and 128,000-token prompts with a 512-token microbatch. At 128K, reducing its microbatch to 256 reached 553.9 input tok/s and recovered all 290 coding cases, including four missed at 512. At 512 it passed all eight reasoning questions with thinking enabled at both windows. [Tiled input results and likelihood checks](outputs/hip-prefill/README.md#tiled-attention-at-64k-and-128k) · [IQ4_XS activation packing in v3.1](outputs/iq4-activations/README.md)

[Feed-forward gate and up fusion](outputs/ffn-swiglu/README.md) combines both IQ4_XS projections and SwiGLU in one native RDNA3 kernel after packing the input. It cut isolated operator time by 10.7–11.0% with bit-identical outputs.

[Decode attention wave scheduling](outputs/decode-attention/staging/README.md) tests four ways to stage the long key/value cache during answer generation. The released kernel was faster on the 64K and 128K workloads.

[Cooperative attention merge](outputs/decode-attention/merge/README.md) reduces full five-query attention time from 500 to 480 µs at 64K and from 956 to 912 µs at 128K. It preserves the order of the FP32 sums.
