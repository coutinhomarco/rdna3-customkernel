# GPU time for prompt processing after a long prefix

Both builds processed exactly **1,463 newly evaluated tokens** after restoring the same checkpoint for each window. The request asked for one output token. These captures isolate prompt processing deep in the context window. The [full cold-prompt runs](../../hip-prefill/README.md) measure the entire 63,200- and 128,000-token inputs.

| GPU contribution, milliseconds (% of recorded GPU time) | v3 at 64K | Tiled HIP at 64K | v3 at 128K | Tiled HIP at 128K |
|---|---:|---:|---:|---:|
| Attention | 1,997.4 (53.7%) | 1,014.6 (36.8%) | 3,929.8 (68.7%) | 1,989.7 (53.3%) |
| Quantized matrix–matrix weights | 1,279.7 (34.4%) | 1,330.4 (48.3%) | 1,276.6 (22.3%) | 1,317.3 (35.3%) |
| Other kernels | 143.4 (3.9%) | 146.2 (5.3%) | 155.9 (2.7%) | 158.7 (4.3%) |
| Block dequantization | 62.3 (1.7%) | 10.8 (0.4%) | 122.8 (2.1%) | 10.9 (0.3%) |
| Gated delta network | 58.8 (1.6%) | 60.9 (2.2%) | 59.7 (1.0%) | 60.3 (1.6%) |
| Quantized matrix–vector weights | 52.6 (1.4%) | 52.7 (1.9%) | 53.1 (0.9%) | 53.3 (1.4%) |
| Activation quantization | 49.6 (1.3%) | 50.8 (1.8%) | 49.8 (0.9%) | 50.5 (1.4%) |
| Dense matrix multiplication | 38.2 (1.0%) | 38.8 (1.4%) | 39.5 (0.7%) | 38.3 (1.0%) |
| RMSNorm | 32.8 (0.9%) | 33.2 (1.2%) | 32.8 (0.6%) | 33.2 (0.9%) |
| Attention reductions | 1.7 (0.0%) | 18.1 (0.7%) | 2.4 (0.0%) | 18.8 (0.5%) |
| Total | 3,716.5 | 2,756.5 | 5,722.2 | 3,731.1 |

The quantized matrix–matrix kernels process a block of prompt tokens together. The separate [generation profile](../README.md) computes matrix–vector contributions during speculative decoding. The tiled prefill build here uses mode 12, with 256-query microbatches and two 16-key score fragments per softmax update. [Results by symbol and weight format](summary.json) · [Request and server timings](server-results.json)

HIP graph capture was disabled. Each process warmed up on an identical suffix, erased its slot and restored the original checkpoint before recording. A HIP event pair surrounds each intercepted host or module kernel launch. The totals sum recorded kernel durations and exclude host work, idle queue gaps and independent memory copies. Timed server throughput for the complete cold prompts used normal graph settings. The event files contain milliseconds, launch API and kernel symbol for each event. [v3 at 64K](v3-64-events.tsv.gz) · [Tiled HIP at 64K](tiled-64-events.tsv.gz) · [v3 at 128K](v3-128-events.tsv.gz) · [Tiled HIP at 128K](tiled-128-events.tsv.gz)

## Reproduce

Use the v3 and tiled build instructions, a built server for each, and the v3 benchmark fixture. The collector expects saved v3 slots named `63200.bin` or `128000.bin` in the supplied `--states` directory. A direct-mode run of the published [server benchmark](../../rdna3-decode-v3/bench/compare.py) creates `prefix.bin` in its output directory. Give each checkpoint the corresponding name in your profiling directory. From this directory, run the commands with absolute paths for the launcher, fixture and states.

```sh
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include events.cpp -ldl -o /tmp/gfx1100-events.so
python3 collect.py --window 128 --launcher "$LAUNCHER" --fixture "$FIXTURE" \
  --interposer /tmp/gfx1100-events.so --states "$STATES" --out /tmp/prompt-profile --mode 12
python3 summarize.py /tmp/prompt-profile/events.tsv /tmp/prompt-profile/summary.json
```

The [IQ4_XS prompt matrix benchmark](../../prompt-matmul/README.md) compares five tile widths on the six target-model shapes at 183, 256 and 512 tokens per call.
