# Next-token quality of the fused HIP attention kernels

On the first 16,384-token chunk of WikiText-2 test data, the 32-key tiled kernel chose the same highest-probability token as HIP v3 at **98.620%** of the 8,191 scored positions. Its perplexity was **3.5442**, against **3.5458** for v3. The estimated paired perplexity ratio was **0.999566 ± 0.000610** (one reported standard error). This chunk gives little evidence of a difference in average likelihood. Individual predictions changed. [Results, GPU dispatches and runtime hashes](results.json)

| HIP attention path | Perplexity | Mean KL divergence from v3 | Same top token |
|---|---:|---:|---:|
| v3 replay | 3.545760 | 0.000000 | 100.000% |
| First fused kernel, mode 3 | 3.544476 | 0.001169 | 98.718% |
| 32-key tile, mode 12 | 3.544223 | 0.001162 | 98.620% |
| 32-key tile with FP16 rounding residual, mode 17 | 3.542686 | 0.001106 | 98.901% |

Each build used identical preceding corpus tokens at every position. The stock replay measures the effect of llama.cpp’s compressed reference logits. The launch observer recorded the HIP kernel in each candidate process. The input was the target model alone with 256-token microbatches and Q5_0/Q4_0 KV. The [separate 64K and 128K server tests](../README.md) evaluate free-running answers with the DFlash2 draft and a fixed token budget.

## Reproduce

Build the pinned llama.cpp revision with the v3, first fused and tiled HIP patches as documented in the parent directory, and build the target `llama-perplexity`. Obtain `wiki.test.raw` with that checkout’s `scripts/get-wikitext-2.sh`. The evaluator expects Python 3.11 or later, absolute paths to the three runtime directories, and a new output directory with space for a temporary 4.07 GB reference-logits file.

```sh
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include observe.cpp -ldl -o /tmp/gfx1100-ppl-observer.so
python3 evaluate.py --binary "$BUILD/bin/llama-perplexity" --control "$V3_RUNTIME" \
    --bulk "$FIRST_FUSED_RUNTIME" --tiled "$TILED_RUNTIME" --observer /tmp/gfx1100-ppl-observer.so \
    --model "$TARGET_GGUF" --corpus "$WIKITEXT" --out /tmp/gfx1100-ppl-results
```

A [continuous 131,072-token evaluation](long-context/README.md) checks full-vocabulary distributions on 511 observed next tokens near each of 64K and 128K. The 512-token-microbatch tiled kernel agreed with the control’s top prediction at 502 and 500 positions respectively.
