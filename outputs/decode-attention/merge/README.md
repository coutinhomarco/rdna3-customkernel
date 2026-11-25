# Ordered split-attention merge on RDNA3

The existing decode kernel partitions the KV cache and computes a partial numerator, maximum and denominator for each partition. Its merge computed the partition weights serially on one GPU lane. Mode 1 uses one wave32 to find the maximum and evaluate up to 64 weights in parallel. It retains the original FP32 multiply-add order for each output and denominator. [HIP kernels](merge.cuh) · [Patch against v3.1](ordered-merge.patch)

| Head-major KV positions, five queries | v3.1 complete attention | Mode 1 complete attention | v3.1 isolated merge | Mode 1 isolated merge |
|---|---:|---:|---:|---:|
| 65,536 | 500.25 µs | 480.09 µs | 31.60 µs | 30.12 µs |
| 131,072 | 955.85 µs | 912.17 µs | 46.48 µs | 33.04 µs |

Complete attention includes reading the quantized KV cache, the partition kernel and both merge passes. The isolated benchmark repeatedly executes only the merge on resident partition results. It has a different cache state. Mode 5, which keeps intermediate results in shared memory and merges in one launch, achieved 24.34 µs on the isolated 128K five-query case. Mode 1 had the lowest geometric mean complete-attention time across both layouts, both speculative widths and the round and nonround context sizes at each window. [Complete-operator timings](operator-summary.json) · [Isolated merge timings](merge-summary.json)

All five variants matched the control’s FP32 output bytes on all 36 complete-operator cases and 10 isolated-merge cases. The full suite includes both KV layouts, all eight supported query counts, finite bias, nonmultiple partitions and fully masked rows. Long cases used 17 GPU-event timings per round for the complete operation and 41 for the isolated merge. Each process ran a forward and reversed sequence of candidates with three control rounds. [Complete output hashes](operator-runs.json) · [Isolated output hashes](merge-runs.json)

## Reproduce

Apply the [v3.1 source patch](../../rdna3-decode-v3.1/README.md) to its pinned llama.cpp revision, then apply `ordered-merge.patch` in that tree. From this directory, supply absolute paths for the source tree and compiled ggml libraries.

```sh
LLAMA_CPP="$LLAMA_CPP" GGML_LIBDIR="$GGML_LIBDIR" bash build.sh /tmp/rdna-merge-build
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 screen.py --bench /tmp/rdna-merge-build/bench --out /tmp/rdna-attention
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 screen.py --bench /tmp/rdna-merge-build/bench --out /tmp/rdna-merge --merge-only
```

With a normal server build, `GGML_RDNA3_MERGE=1` selects the cooperative two-pass kernel. Mode 2 computes narrower 64-feature slices. Modes 3, 4 and 5 merge the two levels within one workgroup using 32-, 64- and 128-feature slices. Mode 0 uses the released v3.1 merge.
