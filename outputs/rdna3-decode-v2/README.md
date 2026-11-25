# RX 7900 XT native decode kernel, v2

Run the new kernel from this directory with `./fast-128 --ctx-size 65536` or `./fast-128 --ctx-size 131072`. Both the target and draft use ROCm0. The launcher reads the installed fast-128 settings, including the model paths. The original Vulkan command and the archived v1 HIP runtime are available alongside this build. [Previous release](../rdna3-decode/README.md) · [Verified v1 archive](../rdna3-decode-v1.tar.zst)

## Measured answer generation

The model was Qwen3.8-27B UD-IQ4_XS with the Q4_K_M DFlash2 draft, four draft tokens and Q5_0 keys / Q4_0 values. The identical-answer workload copies 512 tokens after a 63,200- or 128,000-token project. The open-ended workload generates four Python functions from the same project. All rates in the table count generation steps after the first token and pool them over server decode time.

| Window | Engine | Identical answer, tok/s | Coding answers, tok/s | Hidden code cases | Reasoning questions |
|---|---|---:|---:|---:|---:|
| 64K | Installed Vulkan, earlier run | 71.07 | 59.89 | 290/290 | 2/2 |
| 64K | HIP v1 | 75.90 | 65.50 | 290/290 | 2/2 |
| 64K | HIP v2 | 89.56 | 76.37 | 290/290 | 2/2 |
| 128K | Installed Vulkan, earlier run | 51.18 | 44.79 | 290/290 | 2/2 |
| 128K | HIP v1 | 59.55 | 53.24 | 290/290 | 2/2 |
| 128K | HIP v2 | 78.09 | 69.45 | 290/290 | 2/2 |

The HIP tests used fresh processes, greedy decoding, a seed of 42, and the same target, draft and recurrent prefix checkpoint within each comparison. The scored answers have a budget of 1,600 tokens for code or 2,048 tokens with thinking enabled. Each run saved the generated answer and its scores. Open-ended outputs can differ in text, length and draft acceptance. The identical-answer test verifies the output hash for every run. [All answers, timings and hidden-test scores](model-results.json)

At 64K the v1 → v2 → v1 repeat measured 75.80, 89.30 and 75.89 tok/s. The table pools 8 v1 and 6 v2 copy runs. The median individual run was 76.09 and 89.78 tok/s respectively. 1 of four open-ended coding answers matched v1 byte for byte.

At 128K the v1 → v2 → v1 repeat measured 59.48, 78.00 and 59.48 tok/s. The table pools 8 v1 and 6 v2 copy runs. The median individual run was 59.70 and 78.20 tok/s respectively. 4 of four open-ended coding answers matched v1 byte for byte.

At 64K the server's five highest pre-sampling token log probabilities were captured for up to 48 positions on each coding prompt. On common token histories the highest-probability token agreed at 192/192 positions. Among token IDs present in both top-five lists, mean absolute log-probability change was 0. [Per-position probability captures](token-probabilities.json)

At 128K the server's five highest pre-sampling token log probabilities were captured for up to 48 positions on each coding prompt. On common token histories the highest-probability token agreed at 192/192 positions. Among token IDs present in both top-five lists, mean absolute log-probability change was 0. [Per-position probability captures](token-probabilities.json)

## Fresh prompt processing

| Window | Fresh input tokens | Installed Vulkan, earlier | Tuned Vulkan prefill, earlier | HIP v1, earlier | HIP v2 |
|---|---:|---:|---:|---:|---:|
| 64K | 63,200 | 448.5 | 644.2 | 565.9 | 560.7 |
| 128K | 128,000 | 303.2 | 535.0 | 404.6 | 404.4 |

Rates are input tokens per second. Both v2 cold requests reported zero cached tokens. Bulk prefill uses llama.cpp’s HIP prefill path. The earlier tuned Vulkan implementation has the fastest fresh reads measured here. [Vulkan measurements](../vulkan-fast-128/README.md)

## What changed on the GPU

During a five-query DFlash verification step, six query heads share each KV head. The kernel now handles all 30 query-head rows in one workgroup. It expands a tile of packed keys and values once, then feeds both 16-row matrix-instruction groups. A 512-thread workgroup distributes their output across 16 wave32s. Single- and two-query calls use 256 threads. Padding the rows of the query and probability buffers changes their shared-memory bank mapping. Workgroups for nearby KV heads process the same range of positions.

The Q5_0 and Q4_0 unpacker constructs pairs of exact binary16 integers using AMD byte permutes. Packed half-precision addition and multiplication apply the zero point and scale. Dot products and the weighted value accumulation use inline `v_wmma_f32_16x16x16_f16`. FP32 softmax and the split reductions keep v1’s accumulation order. Masks and tensor strides come from ggml. [HIP kernel](decode.hip) · [Integration patch](llama-gfx1100.patch) · [ISA extracted from the serving library](isa/decode.isa)

| Cache positions | Queries | v1 GPU ms | v2 GPU ms | Speedup |
|---:|---:|---:|---:|---:|
| 65,536 | 1 | 0.593 | 0.415 | 1.43× |
| 65,536 | 5 | 1.143 | 0.495 | 2.31× |
| 131,072 | 1 | 1.102 | 0.786 | 1.40× |
| 131,072 | 5 | 2.117 | 0.913 | 2.32× |

Isolated times include the merge and use medians of 23 device-resident calls. The standalone kernel matched v1 bit for bit on 16 tested shapes. Tests of the packaged HIP libraries exercised both head-major and token-major caches, nonmultiple tails and a fully masked query row. 16/16 produced bit-identical output. Worst normalized mean squared error against stock Vulkan was 6.3e-07, and against the CPU reference on small shapes it was 9.8e-05. [Operator checks and timings](operator-results.json)

## Other places we tested

The 64K instrumented copy traces sampled 16,384 launches per version with HIP graph capture disabled. Per-launch HIP events change scheduling overhead, so the shares below describe the sampled GPU work. Production speed tests used normal graphs.

| Share of recorded GPU event time | HIP v1 | HIP v2 |
|---|---:|---:|
| weight matvec | 48.4% | 56.1% |
| native attention | 22.9% | 10.8% |
| attention merge | 1.0% | 0.9% |
| Q8 activation quantization | 6.0% | 7.0% |
| RMSNorm | 4.2% | 4.9% |

The five-query IQ4_XS operation alone accounted for 17.9% of the v1 trace. Six custom matrix kernels rotated over six real weight tensors and used a median of 57 calls per shape. Across the sum of the six shape medians, four integer-dot variants took 2–32% longer and the two native INT8 WMMA variants took 69–81% longer. The four integer-dot variants matched the reference bit for bit. The production build uses llama.cpp’s existing weight kernels. Whole-partition softmax and transposing the value tile into shared memory were also slower than the selected attention layout at 128K. [Experiment records](experiments.json) · [Source of the six IQ4 prototypes](experiments/iq4-prototypes.patch)

| 64K speculative setting | Copy tok/s | Code tok/s | Hidden cases |
|---|---:|---:|---:|
| v1, 3 draft tokens | 65.14 | 59.01 | 290/290 |
| v1, 4 draft tokens | 76.06 | 65.50 | 290/290 |
| v1, 6 draft tokens | 83.12 | 64.94 | 286/290 |
| v1, 7 draft tokens | 88.69 | 65.33 | 286/290 |
| v2, 5 draft tokens | 88.38 | 72.86 | 286/290 |

The v2 trace contained 3,298 Q8 quantization launches. Of these, 409 reused the preceding quantizer's input address, geometry and shape with only matrix-vector work in between. That is a candidate for sharing the quantized activation between consumers. A graph-level implementation would have to prove the tensor is the same value and preserve its lifetime before reusing the result.

The host previously sustained 615 GB/s in a 256 MiB device copy. The dense target weights and output projection occupy 13.44 GB and its 128K key/value allocation occupies 2.68 GB. Dividing 615 by their sum gives about 38 full target passes per second before other work. DFlash can emit multiple output tokens per target pass, so the end-to-end decode rate depends on acceptance. [Earlier bandwidth measurements](../fast-128-results.md)

Weight reads also remain a substantial cost. A practical next experiment is a one-time, GPU-oriented packing layout for IQ4_XS weights, measured against the cost of its padding at 128K. The six tests above changed computation while keeping the existing GGUF layout.

## Reproduction

The supplied runtime was built on this Linux host with HIP 7.16.0 for gfx1100 from llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. To rebuild it, apply the patch to that revision and use the following CMake configuration. The launcher uses the installed ROCm libraries and the host’s jemalloc. The serving code is distributed under the [llama.cpp license](LLAMA-LICENSE).

```sh
git apply /path/to/llama-gfx1100.patch
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  '-DGGML_CUDA_FA_QUANTS=f16-f16;q5_0-q4_0' -DGGML_HIP_RCCL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build-native --target llama-server -j 6
```

To rerun the paired model tests from this directory, use new output directories. Each comparison stores one temporary long-prefix checkpoint there. The operator harness uses the local llama.cpp source, Vulkan libraries, ROCm and NumPy.

```sh
python3 -B bench/compare.py /tmp/rdna-compare-64 --window 64
python3 -B bench/compare.py /tmp/rdna-reason-64 --window 64 --reason
python3 -B bench/compare.py /tmp/rdna-compare-128 --window 128
python3 -B bench/compare.py /tmp/rdna-reason-128 --window 128 --reason
./build.sh /tmp/rdna-v2-build
python3 -B check.py /tmp/rdna-v2-build /tmp/rdna-v2-checks
```
