# Long-context next-token quality with the released microbatches

The v3.1 and integrated HIP runtimes each processed continuous WikiText-2 text with the target model alone. At the final 128K passage their top choices agreed at 505 of 511 positions, and passage perplexity was 6.5129 and 6.5091 respectively. Both used a 512-token logical batch and the same physical microbatch at a given window. The 64K-window test used 512 and the 128K-window test used 256. At the middle and end of each run, we scored the following observed token at 511 positions, comparing the complete 248,320-token probability distributions. Perplexity describes those passages. The two 65,536-token checkpoints cover the same text under different window and microbatch settings. [Per-passage likelihoods, target-token changes and divergence](results.json) · [Capture hashes and kernel dispatch](provenance.json)

| Context | Scored depth | Microbatch | Perplexity, v3.1 → integrated | Same top choice | Integrated choice in v3.1 top five | Mean KL, nats |
|---|---:|---:|---:|---:|---:|---:|
| 64K | 32,768 | 512 | 7.9278 → 7.9477 | 502/511 | 511/511 | 0.00129 |
| 64K | 65,536 | 512 | 3.5075 → 3.4961 | 502/511 | 511/511 | 0.00179 |
| 128K | 65,536 | 256 | 3.5114 → 3.4979 | 500/511 | 511/511 | 0.00168 |
| 128K | 131,072 | 256 | 6.5129 → 6.5091 | 505/511 | 511/511 | 0.00296 |

## Reproduce

Compile [capture.cpp](capture.cpp) against the pinned llama.cpp headers and shared libraries as in the [full-vocabulary capture instructions](../../hip-prefill/likelihood/long-context/README.md). Supply the target GGUF, unmodified WikiText-2 test text, window, output directory and physical microbatch. Run each binary against its own library directory using the settings below. [Distribution comparison](../../hip-prefill/likelihood/long-context/compare.py)

```sh
for window in 65536 131072; do
  micro=512
  if [ "$window" = 131072 ]; then micro=256; fi
  LD_LIBRARY_PATH="$V31_RUNTIME" LD_PRELOAD=/usr/lib/libjemalloc.so.2 \
    GGML_RDNA3_DECODE=1 GGML_RDNA3_PREFILL=0 "$CAPTURE" "$MODEL" "$CORPUS" "$window" "v31-$window" "$micro"
  LD_LIBRARY_PATH="$INTEGRATED_RUNTIME" LD_PRELOAD=/usr/lib/libjemalloc.so.2 \
    GGML_RDNA3_DECODE=1 GGML_RDNA3_PREFILL=12 GGML_RDNA3_REUSE=3 GGML_RDNA3_SWIGLU=4 GGML_RDNA3_MERGE=1 \
    "$CAPTURE" "$MODEL" "$CORPUS" "$window" "integrated-$window" "$micro"
  python3 "$COMPARE" "v31-$window" "integrated-$window" "comparison-$window.json"
done
```
