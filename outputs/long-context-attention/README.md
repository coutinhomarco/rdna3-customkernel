# Long-context attention on the RX 7900 XT

The prompt kernel packs pairs of dequantized Q4_0 values into shared memory so the RDNA 3 matrix instruction can load consecutive values. Each wave checks the actual attention mask for its key partition. A nonzero bias selects the full masking path. Moving 16 more query components to shared memory eliminated nine compiler-reported VGPR spills. The decode kernel uses native wave32 reductions for the softmax maximum and sum, pads the shared score rows and keeps normalization state in registers. [Patch against context-tuned v2](attention.patch) · [Value and mask experiments](../hip-prefill/combined-tiles/README.md) · [Query storage](../hip-prefill/query-storage/README.md) · [Decode experiments](../decode-attention/softmax/README.md)

The packaged HIP backend produced the same FP32 output bytes as v2 on all eight complete ggml attention graphs, including tails, masked rows and finite biases. At 131,072 keys and 256 queries with an explicit causal mask, the paired median fell from 21.80 to 19.16 ms. At 65,536 keys and 512 queries it fell from 20.52 to 18.24 ms. The sampled normalized mean squared errors against FP64 were 5.36e-7 and 4.75e-7 respectively in both builds. [Full graph timings, output hashes and numerical errors](ggml-operators.json)

## Run the measured backend

From the repository root, install into a new directory. The installer reads the tracked v2 archive, applies the backend delta, and checks SHA-256 hashes. The launcher uses the workstation’s fast-128 model and draft paths.

```sh
python3 outputs/long-context-attention/install.py /tmp/rdna3-long-attention
/tmp/rdna3-long-attention/fast-128 --ctx-size 131072
```

Use `65536` for 64K. These windows select the custom prompt kernel. The launcher additionally selects the wave32 decode softmax at 128K. Use `GGML_RDNA3_TUNED_PREFILL=0` or `GGML_RDNA3_SCORE=0` to control each specialization independently. The source applies after the [v2 cumulative patch](../context-tuned-v2/llama-gfx1100.patch) at llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. [Build flags](../rdna3-decode-v2/README.md#reproduction) · [Backend and source hashes](package.json)

For the operator comparison, build `reference.cpp` and `reference64.cpp` using the [prefill benchmark instructions](../hip-prefill/README.md#reproduce). Run `check_operator.py` with the two runtime directories, the two benchmark binaries and a new output directory.
