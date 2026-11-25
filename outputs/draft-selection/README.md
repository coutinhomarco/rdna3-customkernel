# DFlash2 vocabulary selection on the RX 7900 XT

The Q4_K_M draft model has 248,320 vocabulary entries. For a four-token draft, the DFlash2 selector requests the top 16 entries in each of five rows. On that shape, the stock HIP operator took **119.2 µs** and the tile-pruning kernel took **67.5 µs**, a **43.4%** reduction in median time. These are synchronized whole-operator times, including dispatch. [Recorded operator timings](operator-results.json)

The kernel splits a row into 1,024-column tiles and finds each tile’s best token. It retains the 16 tiles with the highest maxima. Every discarded tile has at least 16 other tokens ahead of its maximum, so it cannot contain a winner. The final two steps select the top 16 tokens from each retained tile and merge those shortlists. A 64-bit key combines the stock ordered FP32 representation with the inverse column index, giving smaller token IDs priority on ties. The output is sorted. The existing ggml operation promises an unordered candidate set. [Tile-pruning kernel and dispatch](pruned-top16.patch)

A second implementation sorted every tile before merging. It took 169.9 µs on the five-row projection in the initial screen. Both prototypes dispatch only for gfx1100, FP32 contiguous input, 16 requested candidates, one to eight rows and 32,768 to 1,048,576 columns. [All-tiles kernel](all-tiles-top16.patch)

## Operator checks

The harness checks the complete *set* of 16 token IDs per row against an independent CPU partial sort. It covers seeded random data, repeated maxima, signed zeros, infinities and a NaN. Across five shapes there are 72 row comparisons per process. The largest test has 1,048,576 columns, and two shapes have unaligned row lengths. Timing uses 10 warmup calls and 57 measured calls per shape with inputs resident on the device. The reported five-row comparison uses the median of two fresh-process medians per kernel, with stock runs first and last. [Operator harness](bench.cpp) · [All measured shapes](operator-results.json)

## Reproduce

Set `LLAMA`, `EXPERIMENT` and `build` to absolute paths to the pinned llama.cpp checkout, this directory, and its HIP build directory. Apply the v2 attention patch and build as described in the [v2 instructions](../rdna3-decode-v2/README.md#reproduction). Keep a copy of that build as the control. Apply one selection patch to the same source and rebuild. The two patches are alternatives.

```sh
git -C "$LLAMA" apply "$EXPERIMENT/pruned-top16.patch"
cmake --build "$build" --target llama-server -j 6
g++ -O3 -std=c++17 "$EXPERIMENT/bench.cpp" -I"$LLAMA/ggml/include" -L"$build/bin" \
  -Wl,-rpath,"$build/bin" -lggml-hip -lggml-base -o "$build/top16-bench"
LD_PRELOAD=/usr/lib/libjemalloc.so.2 "$build/top16-bench"
```

For the serving comparison, point the release comparison harness at launchers for the two builds. It measures a fresh prompt, restores a common prefix checkpoint, and grades the generated answers. Use separate output directories for 64K, 128K and the corresponding reasoning runs. [Serving harness and task fixture](../rdna3-decode-v2/bench/compare.py)
