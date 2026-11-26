# GPU time early and late in one 128K context

The RX 7900 XT evaluated 1,536 new tokens after an 8,192-token prefix and another 1,536 after a 122,880-token prefix. Native attention accounted for 1,778 ms more GPU time at the later position. The total recorded increase was 1,767 ms. Quantized matrix multiplication decreased by 21 ms. [Event totals by symbol](summary.json) · [Server counters](runs.json)

| GPU kernel family | Early ms | Early share | Late ms | Late share |
|---|---:|---:|---:|---:|
| Quantized matrix–matrix products | 1,357.0 | 71.6% | 1,336.3 | 36.5% |
| Native tiled attention | 175.7 | 9.3% | 1,954.1 | 53.3% |
| Partition merge | 18.7 | 1.0% | 18.6 | 0.5% |
| Gated delta network | 62.4 | 3.3% | 61.6 | 1.7% |
| Activation quantization | 44.8 | 2.4% | 44.6 | 1.2% |
| All recorded kernels | 1,896.5 | 100% | 3,663.3 | 100% |

One context-tuned v2 process tokenized the project fixture, then processed four progressively longer token-ID prefixes in one slot. The two measured requests each evaluated six 256-token microbatches with one output token. The server confirmed the exact cached and evaluated counts in each request. This samples two points along the prompt. Recorded times sum HIP event durations with graphs disabled. Normal cold-prompt throughput is measured separately. [Early events](early.tsv.gz) · [Late events](late.tsv.gz) · [Fresh prompt speed by position](../../context-tuned-v2/prompt-depth/README.md)

Build the event interposer from the [existing prefill collector](../prefill/README.md). Run `python3 collect.py --launcher "$V2/fast-128" --interposer /tmp/gfx1100-events.so --out /tmp/prompt-depth` from this directory with an unused output directory.
