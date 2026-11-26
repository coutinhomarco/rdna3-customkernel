# Unmeasured gfx1100 prototypes

Both native libraries compiled for gfx1100. GPU correctness tests and timing runs were queued when the experiment was halted. The measured 64K vLLM build used the packed selector and the upstream Octave decode and GGUF matrix kernels.

The five-query WMMA specialization fits the target's five verification positions times six query heads per KV head into two 16-row tiles. The build script extracts device code from the pinned vLLM revision documented above. The screen compares splits, outputs and timing against upstream at 63,200 and 128,000 tokens.

The IQ4_XS prototype packs BF16 activations with the plugin's Q8_1 rounding and reuses decoded weights across one to five token columns. The screen compares it with the plugin on six actual target weights.
