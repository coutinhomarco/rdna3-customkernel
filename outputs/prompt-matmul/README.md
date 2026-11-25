# IQ4_XS matrix multiplication during prompt processing

On the RX 7900 XT, the standard llama.cpp tile selection was the fastest tested option for both 256 and 512 prompt tokens in a microbatch. At 183 tokens, forcing a tile width of 96 changed the weighted time by just 0.15%, within the spread of the control repeats. The server keeps its standard tile selection. [Per-shape medians](summary.json) · [39 process runs and output hashes](runs.json)

| Prompt tokens per call | Standard | Tile 32 | Tile 48 | Tile 64 | Tile 96 | Tile 128 |
|---:|---:|---:|---:|---:|---:|---:|
| 183 | 116.53 | 175.51 | 125.59 | 119.87 | 116.36 | 145.83 |
| 256 | 146.19 | 225.11 | 178.63 | 154.57 | 166.48 | 146.75 |
| 512 | 269.03 | 445.51 | 311.76 | 288.05 | 308.40 | 269.99 |

Times are estimated milliseconds for one pass through the 233 target-model IQ4_XS layer matrices. Each estimate sums the median synchronized ggml call for each of six representative tensor shapes, weighted by its occurrence count. Each process warmed up eight times and timed 39 calls per shape with deterministic activations. All output buffers were bit-identical to the corresponding control. This comparison measures isolated operators. The motivation came from the 64K tiled-attention trace, where quantized matrix–matrix products across all weight formats took 48.3% of GPU time on a 1,463-token suffix. [Prompt GPU profile](../gpu-profile/prefill/README.md) · [Separate answer-generation matrix–vector experiment](../iq4-activations/README.md)

## Reproduce

Build the [HIP v3 runtime](../rdna3-decode-v3/README.md) at the pinned llama.cpp revision. Save that runtime as the control. Apply the tile override patch and rebuild the candidate. The override operates only in the IQ4_XS prompt path on the tested architecture. The benchmark uses Python 3 with NumPy, jemalloc and the target GGUF. Supply absolute paths for the checkout, experiment, model and runtime directories.

```sh
git -C "$LLAMA" apply "$EXP/prompt-tile.patch"
cmake --build "$LLAMA/build-native" --target ggml-hip -j 6
g++ -O3 -std=c++17 "$EXP/bench.cpp" -I"$LLAMA/ggml/include" -L"$CONTROL" \
    -Wl,-rpath,"$CONTROL" -lggml-hip -lggml-base -o /tmp/gfx1100-prompt-bench
python3 "$EXP/screen.py" --bench /tmp/gfx1100-prompt-bench --control "$CONTROL" \
    --candidate "$CANDIDATE" --model "$TARGET_GGUF" --out /tmp/gfx1100-prompt-results
```

A [custom wave32 loader](wave-loads/README.md) also tested one, two and four packed words per lane while combining weight and scale staging.
