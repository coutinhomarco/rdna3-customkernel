# Independent integer accumulators in the IQ4_XS dot product

The native kernel normally issues eight packed integer dot products into one accumulator per column and tile. This prototype splits them into two or four independent integer sums and combines them before applying the original FP32 scales. Each sum covers at most 32 signed-byte products, which fit in int32. The experiment changes the dependency chain inside the tile loop. The separate wave32 reduction experiment changes the sum across lanes after that loop. [HIP patch against context-tuned v2](dot-chains.patch) · [Wave32 reductions](../../weight-projections/wave-reduce/README.md)

| Token columns | One chain, µs | Two chains, µs | Four chains, µs |
|---|---:|---:|---:|
| 4 | 433.33 | 432.59 | 431.13 |
| 5 | 440.92 | 439.69 | 441.76 |

Each entry sums the six per-tensor medians across processes. Four chains improved the four-column aggregate by 0.51% and worsened the five-column aggregate by 0.19%. Two chains changed the aggregates by less than 0.3% and its repeated process totals overlapped the control range. We retained the current kernel. All 14 processes produced byte-identical outputs for the six actual model projections. The single-chain controls exactly reproduced both shipped instruction streams. All variants retained 73 / 83 VGPRs per lane at four / five columns, and the split chains increased the static instruction count in both kernels. [Per-process measurements and output hashes](runs.json) · [Aggregate timings](summary.json) · [Compiled kernel statistics](assembly.json)

For reproduction, apply the patch after the [context-tuned v2 source patch](../../context-tuned-v2/llama-gfx1100.patch) and rebuild the backend. Run the [six-shape screen](../screen.py) with `--mode-env GGML_RDNA3_DOT_CHAINS --modes 1 2 4 1 4 2 1`, the target GGUF, the patched runtime and the [projection benchmark](../../weight-projections/bench.cpp).
