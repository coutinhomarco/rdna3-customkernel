# Fused prompt attention on the RX 7900 XT

The first integrated HIP prototype processed a fresh 63,200-token prompt **12.4% faster** than HIP v3. On the 128,000-token prompt, it rose from **403.7 to 488.7 input tok/s**, saving **55.2 seconds**. The recommended HIP release is [v3.1](../rdna3-decode-v3.1/README.md). At 128K the generated reader function regressed on four boundary cases, and at 64K the prototype exhausted its 2,048-token thinking budget on the midnight-handoff question.

| Window | Engine | Fresh input tok/s | Prompt seconds | Coding cases | Direct JSON | Thinking JSON | Incident handoff |
|---|---|---:|---:|---:|---:|---:|---:|
| 64K | HIP v3 | 560.2 | 112.8 | 290/290 | 0/8 | 8/8 | 1/1 |
| 64K | Fused HIP | 629.8 | 100.4 | 290/290 | 1/8 | 7/8 | 1/1 |
| 128K | HIP v3 | 403.7 | 317.1 | 290/290 | 1/8 | 8/8 | 1/1 |
| 128K | Fused HIP | 488.7 | 261.9 | 286/290 | 2/8 | 8/8 | 1/1 |

Fresh direct requests used the same prompt bytes, target and draft GGUFs, quantized KV settings, 256-token microbatches and zero cached input. Each direct task suite used its own engine’s freshly produced checkpoint. The v3 thinking control used the common checkpoint from the published v2/v3 comparison. The prototype computed its own thinking checkpoint from scratch. Thinking adds 40 template tokens to the initial prompt. At 128K, the prototype passed all eight thinking tasks. [Raw model results](model-results.json) · [v3 quality controls](../answer-quality/README.md)

On the same two direct prompts, the original fast-128 Vulkan profile achieved 448.5 and 303.2 input tok/s. The tuned Vulkan profile achieved 644.2 and 535.0. The local speed plot uses elapsed server time and interpolates the boundaries of each 16,000-token interval. The x-axis ends at 128,000 tokens. [Curve data](128k-prefill-curves.json) · [Vulkan measurements](../vulkan-fast-128/README.md)

![Processing time and local input speed for the same 128,000-token prompt on five configurations](128k-prefill.png)

## Tiled attention at 64K and 128K

With the 32-key tiled kernel (mode 12), the fresh 63,200-token prompt took **93.05 seconds (679.2 tok/s)** with 256-token microbatches and **87.73 seconds (720.4 tok/s)** with 512-token microbatches. Both runs used a 512-token logical batch and zero cached input. Each passed 290/290 hidden coding cases, two exact copies, one of eight direct JSON questions and the incident handoff. Each answered from its own freshly built checkpoint. [Requests, answers and timings](tiled-64k-results.json)

At 128K, the 512-token microbatch processed all 128,000 uncached tokens in **218.88 seconds (584.8 tok/s)**. The original fast-128 Vulkan run took 422.18 seconds, tuned Vulkan took 239.23 seconds and HIP v3 took 317.07 seconds. The tiled run passed 286/290 coding cases, 1/8 direct JSON tasks, 1/1 incident handoff and 2/2 copies. The generated function reduced the minute modulo 1,440, then missed the part of the teal access interval after midnight. It failed at minutes 0, 59, 1,440 and 1,499. The released v3.1 build passed all four. [Tiled 128K answers and timings](tiled-128k-results.json)

With the microbatch fixed at 512, switching only the prefill attention kernel raised throughput by **15.2% at 64K** and **26.5% at 128K** in one fresh run per configuration. The stock-attention control passed all 56 reader cases at 128K, including the four midnight boundaries that tiled attention missed. Increasing the microbatch alone therefore did not reproduce that regression on this prompt. Both kernels passed the incident handoff at both windows. [Stock 512-token controls and generated answers](stock-512-controls.json)

| Fresh input tokens | Stock attention tok/s | Tiled attention tok/s | Prompt time saved | Stock / tiled coding cases | Stock / tiled direct JSON |
|---:|---:|---:|---:|---:|---:|
| 63,200 | 625.46 | 720.40 | 13.32 s | 290 / 290 out of 290 | 0 / 1 out of 8 |
| 128,000 | 462.16 | 584.80 | 58.08 s | 290 / 286 out of 290 | 2 / 1 out of 8 |

Reducing the tiled kernel’s microbatch from 512 to 256 at 128K restored **290/290 coding cases**, including all 56 reader cases. The 128,000-token prompt took **231.09 seconds (553.90 tok/s)**, 12.21 seconds longer than the 512-token run. Its exact copy and incident handoff passed, and direct JSON scored 2/8. This result is from one fresh prompt. Separately, the 64K tiled kernel with 512-token microbatches passed 8/8 JSON tasks with thinking enabled on its own freshly processed prefix. On the 128,040-token thinking prompt, mode 12 with 512-token microbatches reached 583.39 input tok/s and answered all eight JSON questions correctly. [128K at 256](tiled-128k-u256.json) · [64K with thinking](tiled-64k-thinking.json) · [128K with thinking](tiled-128k-thinking.json)

A separate [teacher-forced WikiText-2 evaluation](likelihood/README.md) compares the next-token distributions of both fused kernels and a higher-precision variant against v3.

## GPU implementation

The new kernel reads packed Q5_0 keys and Q4_0 values directly and stages FP16 tiles in shared memory. It uses gfx1100 wave32 matrix instructions for both dot products, an online softmax with FP32 state and a final merge across 16 KV partitions. Mode 3 keeps the query fragments in registers with 16 waves per workgroup. Mode 5 splits each 16-row query tile between two cooperating waves. The dispatch targets 128–512 queries, head width 256, 24 query heads and four KV heads, with an explicit shared FP16 mask. Other shapes retain the existing backend path. [Base kernel and allocation patch](fused-prefill.patch) · [Head-major and token-major operator checks](operator-results.json)

The subsequent 32-key tile (mode 12) keeps half the query features in shared memory and delays normalization until two score fragments are ready. It skips output rescaling when every query row in the wave keeps its previous maximum. On a head-major causal mask with 256 queries and 131,072 key positions, full operator time was **42.81 ms for stock HIP, 28.86 ms for mode 3 and 22.54 ms for mode 12**. The corresponding normalized mean squared errors against double precision were 4.56e-6, 5.36e-7 and 5.36e-7 on the sampled rows. The reference dequantizes the actual weight blocks and uses FP64 for scores, softmax and weighted values. Mode 17 adds a second value product to recover the FP16 rounding residual of softmax weights. Mode 18 passes probability fragments between wave lanes through shuffles. [Forty kernel and mask combinations](tile-results.json) · [Tiled kernel patch](tiled-prefill.patch) · [Standalone tile screen](tile-screen.json)

An independent experiment checks each actual mask row for a contiguous run of zeros followed by negative infinity. With 131,072 keys the per-query boundary reduced the causal operator from 29.29 to 27.33 ms. With a finite bias mask it increased time from 28.85 to 34.07 ms. All compared outputs matched byte for byte, including mixed rows and holes. [Mask timings and hashes](mask-results.json) · [Independent compression patch](mask-prefix.patch)

## Reproduce

Apply the complete [v3 patch](../rdna3-decode-v3/llama-gfx1100.patch) to llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`, then apply `fused-prefill.patch`. For modes 12, 17 and 18 also apply `tiled-prefill.patch`. For the separate mask-compression experiment start from the fused patch, apply `mask-prefix.patch` and set `GGML_RDNA3_MASK_PREFIX=1` with mode 3. Use the [v3 HIP build configuration](../rdna3-decode-v2/README.md#reproduction). Keep this build in a separate runtime. The following commands assume LLAMA is the patched checkout, BUILD its compiled directory, and LAB this directory, all absolute paths.

```sh
g++ -std=c++17 -O3 -I"$LLAMA/ggml/include" "$LAB/bench/reference64.cpp" \
  -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" -lggml-base -o /tmp/rdna-fp64
g++ -std=c++17 -O3 -I"$LLAMA/ggml/include" "$LAB/bench/reference.cpp" \
  -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" -lggml-hip -lggml-cpu -lggml-base -o /tmp/rdna-bulk-op
python3 "$LAB/bench/operators.py" --reference64 /tmp/rdna-fp64 --bench /tmp/rdna-bulk-op \
  --runtime "$BUILD/bin" --out /tmp/rdna-bulk-results
```

For the server comparison, copy the v3 launcher and compiled runtime to a separate directory, then replace its runtime HIP library with your candidate library. From the repository root, select the candidate launcher and use a new output directory for each run.

```sh
GGML_RDNA3_PREFILL=3 python3 outputs/rdna3-decode-v3/bench/compare.py /tmp/fused-64 \
  --window 64 --control outputs/rdna3-decode-v3/fast-128 --candidate "$CANDIDATE/fast-128" --own-prefix --expanded
GGML_RDNA3_PREFILL=3 python3 outputs/rdna3-decode-v3/bench/compare.py /tmp/fused-128-think \
  --window 128 --control outputs/rdna3-decode-v3/fast-128 --candidate "$CANDIDATE/fast-128" --own-prefix --expanded --reason
```

The [long-prefix GPU trace](../gpu-profile/prefill/README.md) records the attention, matrix multiplication and dequantization contributions for v3 and the tiled kernel during prompt ingestion.
