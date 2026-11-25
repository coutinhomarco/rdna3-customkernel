# Splitting IQ4_XS projection columns across RDNA3 waves

The integrated kernel assigned one wave32 to each weight row and reused the decoded weights across all four or five activation columns. Five alternatives specialized the feature counts and issued aligned weight reads. Four of those assigned different column ranges to different waves. The control had the shortest combined time across the six model projections at each width. The integrated launcher continues to use it. [Per-tensor timings](summary.json) · [All process measurements and output hashes](operator-runs.json)

| Mode | Wave assignment | Four columns, sum of medians (µs) | Five columns, sum of medians (µs) |
|---:|---|---:|---:|
| 0 | Integrated control | 433.91 | 439.64 |
| 1 | One wave per row, fixed feature count | 464.89 (+7.1%) | 486.89 (+10.7%) |
| 2 | Two neighboring waves per row | 438.97 (+1.2%) | 491.07 (+11.7%) |
| 3 | One neighboring wave per column | 552.52 (+27.3%) | 659.08 (+49.9%) |
| 4 | Two column groups in separate workgroups | 543.06 (+25.2%) | 559.48 (+27.3%) |
| 5 | One column per workgroup Y index | 675.67 (+55.7%) | 764.34 (+73.9%) |

Each of 26 processes evaluated six real GGUF tensors, covering feature counts of 5,120, 6,144 and 17,408. A process rotated through the tensors, warmed each graph 16 times and took the median of 89 synchronized ggml graph calls per tensor. The screen ran modes 1 through 5 in forward and reverse order with three interleaved controls per column count. Every output buffer matched the control byte for byte. Separate instrumented processes confirmed all 30 mode/width/feature-count kernel combinations. [HIP launch symbols](dispatch.txt)

A separate offline experiment keeps the existing work assignment and changes the final lane reduction. [RDNA 3 permutation instructions and emitted-code checks](reduction/README.md)

## Reproduce

Apply the [combined HIP patch](../context-tuned/llama-gfx1100.patch) to llama.cpp `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`, then apply [the column scheduling patch](column-split.patch) in the same checkout. Build the gfx1100 HIP backend and the [projection benchmark](../weight-projections/bench.cpp) using the [existing build instructions](../weight-projections/README.md#reproduce). Supply absolute paths to the benchmark, original target GGUF and directory containing the new shared libraries.

```sh
python3 screen.py --bench "$BENCH" --model "$TARGET_GGUF" --runtime "$HIP_LIBDIR" --out /tmp/iq4-columns
```
