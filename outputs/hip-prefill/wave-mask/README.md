# Detecting zero attention bias within a wave

Each wave checks the mask rows of its own 16 query heads. When every covered bias is zero, the kernel can skip bias loads and additions for complete tiles. The fallback reads arbitrary half-precision bias values, handles holes and applies the existing bounds checks. Mode 1 checks each KV partition. Mode 2 checks each 32-key tile. Mode 3 tests a native cross-row softmax exchange independently. Modes 4 and 5 add that exchange to modes 1 and 2. [Source patch](wave-mask.patch)

All five candidates matched the control across the eight complete-operator fixtures. On 123,136 keys and 256 queries, the partition check with native exchange took 18.65 ms versus 19.93 ms with a stored causal mask. On 131,072 keys with a nonzero bias mask and holes it took 22.09 ms versus 21.18 ms. [Operator medians](operator-summary.json) · [Timings and output hashes](operator-runs.json.gz) · [Compiler resources](resources.json)

Apply the patch to context-tuned v2. Use the [operator build script](../../decode-attention/softmax/build.sh) with the second argument `wave-mask`, then run the [prefill screen](../value-layout/screen.py) with `--explicit-causal` and the path to your built benchmark.
