# Sharing the packed activation between two decode projections

A trace of 4,096 four- and five-column matrix–vector calls in HIP v3.1 found 1,958 successive calls consuming the same source tensor. Of those, 1,061 pairs used the standard Q8 representation twice and 223 used the packed IQ4_XS representation twice. The trace records successive projection calls. Other operations can run between them. The prototype only combines two immediately adjacent matrix products in the ggml graph. [Trace counts](call-counts.json) · [Raw call sequence](projection-calls.tsv.gz)

For an eligible pair, the first matrix product packs the activation into one temporary allocation. The second reads that allocation on the same HIP stream. Each projection runs its original weight kernel, and both outputs retain their storage and execution order. The code requires the same input tensor, matching scratch layouts and eligible device-local matrices, excludes graph regions with concurrent streams, and checks for overlapping writes. The shared buffer lives only for the two launches. [Patch relative to v3.1](share-input.patch)

| Real pair of weights | Columns | v3.1 µs | Shared activation µs | Reduction |
|---|---:|---:|---:|---:|
| Layer 0 state-space alpha and beta | 5 | 46.58 | 42.97 | 7.7% |
| Layer 0 attention QKV and gate | 5 | 99.25 | 95.38 | 3.9% |
| Layer 0 feed-forward gate and up | 5 | 231.10 | 227.60 | 1.5% |
| Layer 7 attention key and value | 5 | 55.86 | 52.39 | 6.2% |

The operator screen used nine two-output graphs at each width, with two fixed activation seeds. Inputs included shared activations, distinct activations of identical shape, mixed weight formats and pairs using different packing formats. Both output tensors were bit-identical to the v3.1 control in every process. Five of the nine cases dispatched the new path at both widths. Times cover the synchronized ggml graph call. These figures measure isolated pairs. [Per-shape timing](summary.json) · [Runs and output hashes](runs.json) · [Five-column dispatches](dispatch-5.txt)

## Answer generation at 64K and 128K

The patched server dispatched projection sharing at both four and five columns. On the same restored prefix as v3.1, it produced identical full answers on all four coding tasks at both windows, passed all 290 executable cases per window and returned the exact source text on all three copy requests per window. The five most likely token IDs and their log probabilities matched v3.1 exactly at all 192 sampled answer positions per window. These checks exercise generation from an existing KV state. [Generated answers, hashes and grades](server-quality.json) · [Server dispatches](server-dispatch.txt)

## Reproduce

Start with the [v3.1 source and build](../rdna3-decode-v3.1/README.md), then apply `share-input.patch` and build a second runtime. Mode 1 shares standard Q8 packs, mode 2 shares IQ4_XS packs, and mode 3 enables both. Use separate control and candidate runtime directories and absolute paths.

```sh
g++ -O3 -std=c++17 bench.cpp -I"$LLAMA/ggml/include" -L"$CONTROL" -Wl,-rpath,"$CONTROL" \
    -lggml-hip -lggml-base -o /tmp/gfx1100-pairs
g++ -O2 -shared -fPIC -I"$LLAMA/ggml/include" observe.cpp -ldl -o /tmp/gfx1100-pairs-observe.so
python3 screen.py --bench /tmp/gfx1100-pairs --model "$TARGET_GGUF" --out /tmp/gfx1100-pairs-results \
    --control "$CONTROL" --candidate "$CANDIDATE" --observer /tmp/gfx1100-pairs-observe.so
```
