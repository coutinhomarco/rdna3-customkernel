# RX 7900 XT kernels for llama.cpp

This repository contains the Vulkan prefill and native HIP decode experiments for Qwen3.8-27B UD-IQ4_XS on an AMD Radeon RX 7900 XT. The source patches target llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Measurements use a Q4_K_M DFlash2 draft, Q5_0 keys and Q4_0 values.

| Context window | HIP v3 identical-answer output | HIP v3 coding output | HIP v3 fresh input | Tuned Vulkan fresh input |
|---|---:|---:|---:|---:|
| 64K | 92.7 tok/s | 79.5 tok/s | 560.2 tok/s | 644.2 tok/s |
| 128K | 80.6 tok/s | 71.8 tok/s | 403.7 tok/s | 535.0 tok/s |

HIP v3 passed 290 hidden coding cases and two thinking questions at each window. The broader structured-answer suite includes exact-format and reasoning failures with thinking disabled. [v3 performance and quality](outputs/rdna3-decode-v3/README.md) · [v2 release](outputs/rdna3-decode-v2/README.md) · [Vulkan prefill experiments](outputs/vulkan-fast-128/README.md)

## Run the saved HIP build

On the original workstation, extract the packaged HIP runtime and invoke the launcher. The launcher expects the installed fast-128 model profile, ROCm and jemalloc. Other installations can build the source and supply their own model arguments. The model weights are supplied separately.

```sh
cd outputs
sha256sum -c rdna3-decode-v3.sha256
tar --zstd -xf rdna3-decode-v3.tar.zst
./rdna3-decode-v3/fast-128 --ctx-size 131072
```

Use `65536` for the 64K window. The v1 archive and its checksum preserve the earlier kernel. [HIP v1 results](outputs/rdna3-decode/README.md) · [Original fast-128 profile](outputs/fast-128-results.md)

## Further kernel experiments

Multi-row HIP weight projections improved end-to-end generation at both window sizes. [Projection experiments](outputs/weight-projections/README.md)

Eight packed IQ4_XS weight kernels were tested on six model tensors. The fastest reduced their combined operator time by 1.95%. A separate HIP kernel for the DFlash2 vocabulary selector reduced its five-row top-16 operation from 119.2 to 67.5 µs. The 64K and 128K serving tests found no meaningful improvement in answer speed. HIP v3 retains the v2 vocabulary selector. [Weight layouts](outputs/iq4-layout/README.md) · [Vocabulary selection](outputs/draft-selection/README.md)

The [HIP GPU profile](outputs/gpu-profile/README.md) breaks the 64K generation trace down by kernel family and weight format. [Adaptive draft width](outputs/draft-width/README.md) improved exact-copy throughput by 10.7–11.8% across the two windows, with smaller and mixed effects on coding speed.

With thinking enabled, both v2 and v3 passed all eight structured-answer tasks at each context size. [Matched answer-quality evaluation](outputs/answer-quality/README.md)

[Fused HIP prompt attention](outputs/hip-prefill/README.md) reached 629.8 input tok/s at 64K and 488.7 at 128K. Its 64K reasoning and 128K coding regressions keep it experimental. [IQ4_XS activation packing](outputs/iq4-activations/README.md) explores the largest remaining generation kernel family.
