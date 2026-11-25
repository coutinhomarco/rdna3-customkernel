# K/V staging during answer generation

The released attention kernel remained fastest on the RX 7900 XT. Separating the key and value tiles let idle waves unpack values while the score waves computed query–key products. Loading the next key tile earlier also removed a workgroup barrier from the main loop. Both changes together still increased five-query attention time by 10.3% at 64K and 12.1% at 128K in head-major memory. The timed operation includes both merge passes. [All 28 input shapes](summary.json) · [Per-round GPU event times and output hashes](runs.json)

| KV positions and query count | Released kernel | Separate K/V tiles | Unpack V during QK | Also stage next K | Also keep Q in registers |
|---|---:|---:|---:|---:|---:|
| 65,536, one query | 0.406 ms | 0.583 ms | 0.561 ms | 0.588 ms | 0.437 ms |
| 65,536, five queries | 0.499 ms | 0.613 ms | 0.572 ms | 0.550 ms | 0.803 ms |
| 131,072, one query | 0.771 ms | 1.123 ms | 1.085 ms | 1.115 ms | 0.827 ms |
| 131,072, five queries | 0.926 ms | 1.137 ms | 1.072 ms | 1.039 ms | 1.509 ms |

All four alternatives produced the same FP32 output bytes as the released kernel in all 28 cases. The tests covered both head-major and token-major storage, all query counts from one to eight, tails and explicit masks with holes and finite attention biases. Each process used the same device buffers for all modes, reset the output and scratch buffers, and repeated the candidate order in reverse between controls. Long-context entries use medians from 17 GPU-event measurements per round.

For the 16-wave specialization used at four and five queries, separate K/V storage increased workgroup memory from 40,832 to 57,728 bytes. Holding the queries in registers reduced workgroup memory to 40,832 bytes and increased allocated VGPRs from 115 to 238 per lane. None of these specializations reported spills. [Compiler resource counts](resources.json) · [Wave schedules](staged.cuh)

## Reproduce

Use the ggml library and headers from the [pinned v3.1 build](../../rdna3-decode-v3.1/README.md) and a ROCm compiler with gfx1100 support. From this directory run the following commands with absolute paths for the environment variables.

```sh
LLAMA_CPP="$LLAMA_CPP" GGML_LIBDIR="$GGML_LIBDIR" bash build.sh /tmp/rdna-staging-build
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 screen.py --bench /tmp/rdna-staging-build/bench --out /tmp/rdna-staging-results
```
