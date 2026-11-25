# v3.2 serving and quality on the RX 7900 XT

In an interleaved comparison with v3.1, this build improved both answer-generation workloads at both windows. The effects are below 1%. Each build ran two server sessions per window with a common restored prompt, six 512-token exact copies and eight coding completions. Rates pool generation steps after the first token over server decode time. [Individual sessions and GPU traces](../ffn-swiglu/README.md#answer-generation)

| Window | v3.1 → v3.2 copy tok/s | v3.1 → v3.2 coding tok/s | v3.2 fresh input tok/s | Direct / thinking JSON (of 8) |
|---|---:|---:|---:|---:|
| 64K | 93.71 → 94.34 | 80.42 → 80.95 | 558.92 | 0 / 8 |
| 128K | 81.30 → 81.88 | 72.79 → 73.02 | 406.26 | 1 / 8 |

The unpacked archive was then tested through its default launcher. It processed fresh prompts of 63,200 and 128,000 tokens with zero cached input. At each window it passed all 290 primary coding cases, all 189 held-out coding cases, both exact copies and the incident handoff. Its primary answers matched v3.1 byte for byte. On the common thinking-enabled states its eight JSON answers per window matched v3.1. The pre-sampling top-five IDs and probabilities in the timing comparison matched at all 192 measured positions per window. [Cold requests, completions and executable scores](qualification.json.gz) · [Summary](summary.json) · [Verified runtime archive](../rdna3-decode-v3.2.tar.zst)
