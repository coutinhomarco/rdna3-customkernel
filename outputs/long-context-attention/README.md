# Long-context attention on the RX 7900 XT

The prompt kernel packs pairs of dequantized Q4_0 values into shared memory so the RDNA 3 matrix instruction can load consecutive values. Each wave checks the actual attention mask for its key partition. A nonzero bias selects the full masking path. Moving 16 more query components to shared memory eliminated nine compiler-reported VGPR spills. The decode kernel uses native wave32 reductions for the softmax maximum and sum, pads the shared score rows and keeps normalization state in registers. [Patch against context-tuned v2](attention.patch) · [Value and mask experiments](../hip-prefill/combined-tiles/README.md) · [Query storage](../hip-prefill/query-storage/README.md) · [Decode experiments](../decode-attention/softmax/README.md)

The packaged HIP backend produced the same FP32 output bytes as v2 on all eight complete ggml attention graphs, including tails, masked rows and finite biases. At 131,072 keys and 256 queries with an explicit causal mask, the paired median fell from 21.80 to 19.16 ms. At 65,536 keys and 512 queries it fell from 20.52 to 18.24 ms. The sampled normalized mean squared errors against FP64 were 5.36e-7 and 4.75e-7 respectively in both builds. [Full graph timings, output hashes and numerical errors](ggml-operators.json)

## Fresh serving and quality

The XFX RX 7900 XT used the same 253 W cap, 1,275 MHz driver memory setting and −50 mV offset for both builds. The original model, quantized KV types, prompt microbatches and four-token DFlash2 draft were fixed. Each direct run started with zero cached input tokens. The 64K control preceded the candidate, and the 128K candidate preceded the control. [Raw control answers and timing](direct-controls.json.gz) · [Candidate runs and comparisons](qualification.json.gz)

| Window | Fresh input | Prompt tok/s, v2 → tuned | Prompt seconds saved | Coding tok/s, v2 → tuned | Copy tok/s, v2 → tuned |
|---|---:|---:|---:|---:|---:|
| 64K | 63,200 | 743.24 → 764.43 | 2.36 | 86.20 → 86.11 | 98.63 → 98.88 |
| 128K | 128,000 | 571.96 → 601.22 | 10.89 | 75.22 → 76.19 | 86.09 → 87.08 |

Each table entry comes from one fresh direct session. The independent counterbalanced decode comparison found +1.12% coding and +1.41% copying at 128K. In the final 13,312 tokens of the 128K direct input, prompt throughput rose from 422.3 to 454.2 tok/s. The first 16,384 tokens rose from 847.6 to 853.8 tok/s. [Per-interval timings](prompt-depth.json) · [Generation trials](../decode-attention/softmax/serving-summary.json) · [Direct rates](summary.json)

At each window all 13 direct answers matched the release, including four coding answers passing 290/290 cases, the incident handoff and the direct structured results. All three 512-token copies matched their source. The four held-out code answers passed 189/189 cases. With thinking enabled, all eight structured answers matched and passed. With thinking disabled, structured scores were 1/8 at 64K and 2/8 at 128K.

On 1,463 new tokens after restoring a common 128K prefix, native prompt attention fell from 1,927.7 to 1,653.8 ms of GPU time. Total recorded kernel time fell from 3,613.9 to 3,362.7 ms. On a 512-token copy at 128K, toggling only the decode softmax reduced native attention from 12.33 to 11.80 ms per complete speculative cycle. The five-cycle means for all recorded kernels were 62.84 and 62.40 ms. These profiles disabled HIP graphs. Normal serving rates above used the standard graph settings. [Contributions and request counters](profiles.json) · [Prompt control](deep-control.tsv.gz) · [Prompt candidate](deep-tuned.tsv.gz) · [Decode control](decode-0.txt.gz) · [Decode candidate](decode-5.txt.gz)

## Run the measured backend

From the repository root, install into a new directory. The installer reads the tracked v2 archive, applies the backend delta, and checks SHA-256 hashes. The launcher uses the workstation’s fast-128 model and draft paths.

```sh
python3 outputs/long-context-attention/install.py /tmp/rdna3-long-attention
/tmp/rdna3-long-attention/fast-128 --ctx-size 131072
```

Use `65536` for 64K. These windows select the custom prompt kernel. The launcher additionally selects the wave32 decode softmax at 128K. Use `GGML_RDNA3_TUNED_PREFILL=0` or `GGML_RDNA3_SCORE=0` to control each specialization independently. The source applies after the [v2 cumulative patch](../context-tuned-v2/llama-gfx1100.patch) at llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. [Build flags](../rdna3-decode-v2/README.md#reproduction) · [Backend and source hashes](package.json)

For the operator comparison, build `reference.cpp` and `reference64.cpp` using the [prefill benchmark instructions](../hip-prefill/README.md#reproduce). Run `check_operator.py` with the two runtime directories, the two benchmark binaries and a new output directory.

The [convolution input specialization](../conv-concat/README.md) can be installed on top of the attention backend. Add `--with-conv-concat` to the installer command to include it. Both kernel deltas and the launcher are verified against their measured SHA-256 hashes.
