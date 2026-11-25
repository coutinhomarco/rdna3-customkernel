# Ordered split-attention merge on RDNA3

The existing decode kernel partitions the KV cache and computes a partial numerator, maximum and denominator for each partition. Its merge computed the partition weights serially on one GPU lane. Mode 1 uses one wave32 to find the maximum and evaluate up to 64 weights in parallel. It retains the original FP32 multiply-add order for each output and denominator. [HIP kernels](merge.cuh) · [Patch against v3.1](ordered-merge.patch)

| Head-major KV positions, five queries | v3.1 complete attention | Mode 1 complete attention | v3.1 isolated merge | Mode 1 isolated merge |
|---|---:|---:|---:|---:|
| 65,536 | 500.25 µs | 480.09 µs | 31.60 µs | 30.12 µs |
| 131,072 | 955.85 µs | 912.17 µs | 46.48 µs | 33.04 µs |

Complete attention includes reading the quantized KV cache, the partition kernel and both merge passes. The isolated benchmark repeatedly executes only the merge on resident partition results. It has a different cache state. Mode 5, which keeps intermediate results in shared memory and merges in one launch, achieved 24.34 µs on the isolated 128K five-query case. Mode 1 had the lowest geometric mean complete-attention time across both layouts, both speculative widths and the round and nonround context sizes at each window. [Complete-operator timings](operator-summary.json) · [Isolated merge timings](merge-summary.json)

All five variants matched the control’s FP32 output bytes on all 36 complete-operator cases and 10 isolated-merge cases. The full suite includes both KV layouts, all eight supported query counts, finite bias, nonmultiple partitions and fully masked rows. Long cases used 17 GPU-event timings per round for the complete operation and 41 for the isolated merge. Each process ran a forward and reversed sequence of candidates with three control rounds. [Complete output hashes](operator-runs.json) · [Isolated output hashes](merge-runs.json)

## Answer generation

Mode 1 ran in the real server at both context windows. Separate processes compared modes 0 and 1 on the same server binary and restored prompt. The order was control, candidate, candidate, control at 64K, then reversed at 128K. Each process generated three 512-token exact copies and four complete code answers. The table pools generated steps after the first token over server decode time. [Session timings and correctness](serving-summary.json) · [All generated answers](serving-runs.json.gz) · [One-second GPU sensor samples](sensors.json.gz)

| Window | Control → cooperative copy tok/s | Control → cooperative coding tok/s | Five-query merge pair on GPU, control → cooperative |
|---|---:|---:|---:|
| 64K | 93.58 → 93.89 | 80.34 → 80.61 | 34.79 → 25.43 µs |
| 128K | 81.34 → 81.74 | 72.52 → 72.95 | 69.68 → 49.91 µs |

All sessions passed 290/290 coding cases. Every generated code answer matched the v3.1 reference byte for byte, every copy matched its source, and the pre-sampling top-five token IDs and log probabilities matched at all 192 sampled positions per window. The GPU times come from separate 16,384-launch samples with graph capture disabled. Each observation sums the intermediate and final merge launches for one attention call. Absolute serving speed came from normal HIP graph execution. [GPU timings and counts](profile.json) · [64K events](64-events.txt.gz) · [128K events](128-events.txt.gz) · [Reduction-pair analysis](merge_profile.py)

## Reproduce

Apply the [v3.1 source patch](../../rdna3-decode-v3.1/README.md) to its pinned llama.cpp revision, then apply `ordered-merge.patch` in that tree. From this directory, supply absolute paths for the source tree and compiled ggml libraries.

```sh
LLAMA_CPP="$LLAMA_CPP" GGML_LIBDIR="$GGML_LIBDIR" bash build.sh /tmp/rdna-merge-build
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 screen.py --bench /tmp/rdna-merge-build/bench --out /tmp/rdna-attention
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 screen.py --bench /tmp/rdna-merge-build/bench --out /tmp/rdna-merge --merge-only
```

With a normal server build, `GGML_RDNA3_MERGE=1` selects the cooperative two-pass kernel. Mode 2 computes narrower 64-feature slices. Modes 3, 4 and 5 merge the two levels within one workgroup using 32-, 64- and 128-feature slices. Mode 0 uses the released v3.1 merge.
