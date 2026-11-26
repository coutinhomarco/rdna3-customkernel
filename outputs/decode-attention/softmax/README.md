# Wave32 softmax for speculative decode

Five variants change how the gfx1100 decode kernel reduces 32 attention scores and retains its normalization state between KV tiles. Mode 1 uses a native cross-row permutation followed by four DPP row exchanges. Mode 2 pads the shared score rows from 32 to 33 floats. Mode 3 combines modes 1 and 2. Mode 4 carries the running maximum and denominator in registers. Mode 5 combines all three changes. The reduction follows the same FP32 addition order. [Source patch](score.patch)

All 36 operator cases matched the published cooperative-merge build byte for byte, including both KV layouts, all eight query counts, finite masks, fully masked rows and split tails. With the head-major layout at 128,032 positions, mode 5 took 0.761 ms for four queries and 0.788 ms for five, down from 0.830 and 0.855 ms. At 63,232 positions the times were 0.382 and 0.396 ms, down from 0.411 and 0.425 ms. Each long case used 17 HIP event timings per visit with two visits to each variant and three control visits. [Per-shape medians](operator-summary.json) · [Timings and output hashes](operator-runs.json.gz)

Apply the [context-tuned v2 patch](../../context-tuned-v2/llama-gfx1100.patch) to its pinned llama.cpp revision, then apply `score.patch`. Set `LLAMA_CPP` to that tree and `GGML_LIBDIR` to its built runtime. Run these commands from this directory.

```sh
bash build.sh /tmp/score-op score
GGML_RDNA3_MERGE=1 LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 ../merge/screen.py \
  --bench /tmp/score-op/bench --out /tmp/score-run
```

## Answer generation

Each 64K and 128K session restored the same saved prompt at its window and ran four coding tasks, three 512-token copies and 192 positions with five next-token probabilities. The two control and two candidate sessions used the same HIP library with normal graph execution. The 64K order was control, candidate, candidate, control. The 128K order was reversed. All coding answers, grades, copy hashes and sampled top-five distributions matched the released reference. [Complete sessions](serving-runs.json.gz) · [Per-session rates](serving-summary.json)

| Context | Coding tok/s, control → tuned | Exact-copy tok/s, control → tuned |
|---|---:|---:|
| 64K | 86.22 → 86.24 (+0.02%) | 98.45 → 98.20 (−0.26%) |
| 128K | 75.25 → 76.09 (+1.12%) | 85.56 → 86.77 (+1.41%) |

The long-context launcher enables the tuned decode kernel at 128K. Use the [paired serving driver](../../weight-projections/wave-reduce/paired.py) with `--mode-env GGML_RDNA3_SCORE --mask 5` to repeat the comparison.
