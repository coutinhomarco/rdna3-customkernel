# Next-token quality deep into a continuous 128K prompt

With 512-token microbatches, the tiled HIP attention kernel chose the same top token as ordinary HIP at **502/511 positions near 64K** and **500/511 near 128K**. In all 1,022 cases its top choice was among the reference model’s five likeliest tokens. Average likelihood of the observed text was close on both sampled passages. Individual next-token decisions changed. [Results](results.json) · [Capture hashes and GPU dispatch](provenance.json)

| Depth of sampled passage | Ordinary HIP perplexity | Tiled HIP perplexity | Top-token agreement | Mean KL from control | Actual token in top five, control / tiled |
|---|---:|---:|---:|---:|---:|
| 65,536 | 3.5075 | 3.4961 | 98.24% | 0.00179 nats | 445 / 446 of 511 |
| 131,072 | 6.5205 | 6.5022 | 97.85% | 0.00268 nats | 422 / 421 of 511 |

Each backend processed the same first 131,072 tokens of WikiText-2 test text in one continuous context, using 512-token logical and physical batches, the same Qwen3.8-27B IQ4_XS target, Q5_0 keys and Q4_0 values. Each scored 511 observed next tokens in the last microbatch ending at each depth. We compared all 248,320 logits per position. At one position per passage the tiled kernel increased the negative log probability of the observed token by more than half a nat. The largest increases were 1.08 and 0.69 nats, respectively. These two passages sample likelihood. The separate generated-code test at 128K caught four failing boundary cases at microbatch 512. [Answer quality and the 256-token comparison](../../README.md#tiled-attention-at-64k-and-128k)

## Reproduce

Use the [pinned llama.cpp build](../../../rdna3-decode-v3/README.md) for the control and the [tiled attention build](../../README.md#reproduce) for the candidate. Allow about 2 GiB for four temporary full-logit captures. From this directory, supply absolute runtime paths and the WikiText-2 test corpus with the SHA-256 recorded above.

```sh
g++ -O2 -std=c++17 capture.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$CONTROL" \
    -Wl,-rpath,"$CONTROL" -lllama -lggml -lggml-base -o /tmp/rdna-long-capture
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include ../observe.cpp \
    -ldl -o /tmp/rdna-long-observe.so
bash run.sh /tmp/rdna-long-capture "$TARGET_GGUF" "$WIKITEXT" "$CONTROL" "$TILED" \
    /tmp/rdna-long-observe.so /tmp/rdna-long-evaluation
```
