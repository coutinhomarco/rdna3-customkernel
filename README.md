# RX 7900 XT kernels for llama.cpp

This repository contains the Vulkan prefill and native HIP decode experiments for Qwen3.8-27B UD-IQ4_XS on an AMD Radeon RX 7900 XT. The source patches target llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Measurements use a Q4_K_M DFlash2 draft, Q5_0 keys and Q4_0 values.

| Context window | HIP v2 matched-answer output | HIP v2 coding output | HIP v2 fresh input | Tuned Vulkan fresh input |
|---|---:|---:|---:|---:|
| 64K | 89.6 tok/s | 76.4 tok/s | 560.7 tok/s | 644.2 tok/s |
| 128K | 78.1 tok/s | 69.4 tok/s | 404.4 tok/s | 535.0 tok/s |

The HIP v2 release passed 290 hidden coding cases and two reasoning questions at each window size. [GPU source, build instructions and quality measurements](outputs/rdna3-decode-v2/README.md) · [Vulkan prefill experiments](outputs/vulkan-fast-128/README.md)

## Run the saved HIP build

On the original workstation, extract the packaged HIP runtime and invoke the launcher. The launcher expects the installed fast-128 model profile, ROCm and jemalloc. Other installations can build the source and supply their own model arguments. The model weights are supplied separately.

```sh
cd outputs
sha256sum -c rdna3-decode-v2.sha256
tar --zstd -xf rdna3-decode-v2.tar.zst
./rdna3-decode-v2/fast-128 --ctx-size 131072
```

Use `65536` for the 64K window. The v1 archive and its checksum preserve the earlier kernel. [HIP v1 results](outputs/rdna3-decode/README.md) · [Original fast-128 profile](outputs/fast-128-results.md)

## Further kernel experiments

Eight packed IQ4_XS weight kernels were tested on six model tensors. The fastest reduced their combined operator time by 1.95%. A separate HIP kernel for the DFlash2 vocabulary selector reduced its five-row top-16 operation from 119.2 to 67.5 µs. The 64K and 128K serving tests found no meaningful improvement in answer speed. HIP v2 remains the recommended decode build. [Weight layouts](outputs/iq4-layout/README.md) · [Vocabulary selection](outputs/draft-selection/README.md)
