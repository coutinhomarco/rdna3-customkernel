# Native wave32 decode attention on the RX 7900 XT

The kernel computes attention directly on gfx1100 using hand-written AMD matrix instructions. llama.cpp supplies the model, tokenizer, speculative decoder and other operators. The experiment keeps Qwen3.8-27B UD-IQ4_XS, the Q4_K_M DFlash2 draft, Q5_0 keys, Q4_0 values and a four-token draft.

## Generation on the actual model

| Window and backend | Repeated identical answer, tok/s | Four coding answers, tok/s | Hidden code cases | Thinking questions correct |
|---|---:|---:|---:|---:|
| 64K, installed Vulkan | 71.07 | 59.89 | 290/290 | 2/2 |
| 64K, HIP control | 65.81 | 57.28 | 286/290 | 2/2 |
| 64K, HIP with native kernel | 76.40 | 65.59 | 290/290 | 2/2 |
| 128K, installed Vulkan | 51.18 | 44.79 | 290/290 | 2/2 |
| 128K, HIP control | 47.43 | 41.30 | 290/290 | 2/2 |
| 128K, HIP with native kernel | 59.52 | 52.64 | 290/290 | 2/2 |

Each HIP test began in a fresh process. At 64K each engine read the identical 63,200-token project with zero cached tokens. At 128K each read the identical 128,000-token project. Queries shared their own engine’s prefix. The copy prompt was 64,374 or 129,174 tokens. Every backend copied exactly the same 512 tokens on three successive requests in each window. In all 12 HIP copy runs, DFlash accepted 408 of 408 proposed draft tokens. The table also reports open-ended coding, where tokens and acceptance vary. Generation time excludes the first output token, which prefill produces. The throughput for each workload pools generated steps over total server decode time.

The control uses the same executable, HIP libraries, quantized Flash Attention build and runtime configuration, with the custom dispatch disabled. This comparison isolates the kernel. Installed Vulkan supplies a deployment baseline from the earlier runs on this machine. For code questions all systems received the same messages, but generated answers can differ in length and draft acceptance. The 128K historical Vulkan coding run put the coding questions first. [Generation timings, generated code, scores and dispatch evidence](model-results.json)

At 64K the native kernel changed matched-answer throughput by +16.1% against HIP and +7.5% against installed Vulkan.

At 128K the native kernel changed matched-answer throughput by +25.5% against HIP and +16.3% against installed Vulkan.

### Fresh prompt processing

On the same 63,200-token project, native HIP processed 565.9 input tok/s, stock Vulkan 448.5, and the earlier tuned Vulkan prefill build 644.2. On the 128,000-token project the rates were 404.6, 303.2 and 535.0 respectively. The HIP control measured 562.1 and 404.5. Most of a large fresh prompt uses the built-in HIP prefill path. The custom dispatch benefits generation after the prompt is in cache. [Earlier Vulkan prefill and quality tests](../vulkan-fast-128/README.md)

## Answer quality

The code tasks compile and run the model’s four generated Python functions against 290 predeclared inputs. Thinking was disabled for coding, and each answer had up to 1,600 tokens. The invoice and midnight-handoff probes enabled thinking and capped the completion at 2,048 tokens. At 64K both HIP variants returned the correct invoice amounts and midnight handoffs. On code, the 64K HIP control's reader function missed four midnight boundaries. The native build passed all four functions in that window.

128K HIP control passed 290 of 290 cases.

128K native build passed 290 of 290 cases.

For the 128K reasoning follow-up, both HIP processes restored the same target, draft and recurrent checkpoint, prepared with thinking enabled. The two question texts and input token counts match the historical Vulkan questions.

- hip128, cross-file invoices: correct, 1,538 completion tokens.
- hip128, midnight handoffs: correct, 1,423 completion tokens.
- native128, cross-file invoices: correct, 1,744 completion tokens.
- native128, midnight handoffs: correct, 1,490 completion tokens.

The model evidence covers this project, greedy decoding and one hardware and driver configuration. The earlier WikiText perplexity results apply to the separate Vulkan prefill prototype. The native decode quality evaluation here uses actual generated answers.

## The GPU code

Each wave has 32 lanes. A workgroup unpacks the original ggml Q5_0 and Q4_0 blocks directly into on-chip memory. The first matrix instruction computes query/key dot products. The kernel applies the real attention mask and maintains an FP32 softmax maximum and sum. A second matrix instruction multiplies the FP16 weights and values with FP32 accumulation. Independent workgroups process contiguous cache partitions, then one or two reduction passes merge their numerators and denominators. There is no KV repacking step or host/device transfer inside the model operation. [HIP source with inline assembly](decode.hip) · [Disassembly extracted from the serving library](isa/decode.isa) · [AMD wave32 matrix layout](https://gpuopen.com/learn/wmma_on_rdna3/)

The dispatcher accepts this 256-wide, 24-query-head, four-KV-head shape with 1–8 queries, explicit FP16 masks and a cache of 1,024–131,072 positions. It leaves other shapes in llama.cpp, including bulk prefill. Scratch memory belongs to the graph allocation and kernels run asynchronously on its HIP stream. The linked disassembly covers the served attention and merge kernels, extracted from the packaged HIP library. Rebuilding the delivered kernel source reproduced the embedded gfx1100 code object byte for byte (disassembly in [isa/decode.isa](isa/decode.isa)).

The active variant uses 256 threads, 32 positions per tile and 4 or 16 tiles per partition. We screened 18 configurations at each of the one- and five-query shapes. [Integration patch](llama-gfx1100.patch) · [Tuning measurements](tuning.json)

## Isolated attention

| KV positions | Query tokens | Stock Vulkan, ms | Native HIP, ms | Speedup |
|---:|---:|---:|---:|---:|
| 16,384 | 1 | 0.226 | 0.394 | 0.57× |
| 16,384 | 5 | 0.812 | 0.390 | 2.08× |
| 65,536 | 1 | 0.648 | 0.636 | 1.02× |
| 65,536 | 5 | 2.000 | 1.151 | 1.74× |
| 131,072 | 1 | 1.022 | 1.132 | 0.90× |
| 131,072 | 5 | 3.356 | 2.126 | 1.58× |

At 131,072 positions, verifying five queries together benefited from sharing the cache reads. The single-query native call took about 11% longer than Vulkan on the same input.

Each time is the median of 23 host-synchronized, device-resident calls. It includes reduction and submission overhead. The benchmark used identical quantized bytes and real-valued synthetic queries with finite mask biases, holes, causal boundaries and a ragged final partition. Against stock Vulkan, worst normalized mean squared error was 6.3e-07 across 12 shapes. Against the CPU reference it was 9.82e-05 across the five small shapes. The upstream operator test threshold is 5e-4. Generated answers and executable hidden tests supply the separate model-level check. [Per-shape results](operator-results.json)

## Running the build

From this directory, run `./fast-128 --ctx-size 65536` or `./fast-128 --ctx-size 131072`. To reproduce the matched HIP control use `GGML_RDNA3_DECODE=0 ./fast-128 --ctx-size 65536`. The installed `llm-server fast-128` still selects Vulkan. This wrapper reuses the installed profile and resolves both devices to ROCm0. It loads the host’s jemalloc only for the launched server. The packaged HIP runtime on this machine faulted on a misaligned CPU store at queue creation with the default allocator. The benchmarked HIP variants use the same allocator.

The host model runner and ggml benchmarks include code distributed under the [llama.cpp license](LLAMA-LICENSE). The sources target llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Apply the supplied patch in an isolated checkout of that commit, then build with the following options.

```sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  '-DGGML_CUDA_FA_QUANTS=f16-f16;q5_0-q4_0' -DGGML_HIP_RCCL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build-native --target llama-server -j 6
```

For just the kernel, run `./build.sh /tmp/rdna-attn-build` in this directory and `python3 check.py /tmp/rdna-attn-build /tmp/rdna-attn-checks`. The standalone test needs the installed ROCm toolkit, llama.cpp headers, built Vulkan libraries and NumPy. To repeat the 64K model test, run the following from this directory.

```sh
python3 ../vulkan-fast-128/bench/run.py native64 --backend hip --launcher ./fast-128 \
  --ctx-size 65536 --prefix-tokens 63200 --transcription-repeats 3 --code-only \
  --code-tokens 1600 --reasoning-checks --out /tmp/native-results
python3 ../vulkan-fast-128/bench/score.py /tmp/native-results/native64.json
python3 reasoning.py /tmp/native-reasoning
```
