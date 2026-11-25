# RX 7900 XT native decode kernels, v3.1

This build packs temporary activations for the four- and five-column IQ4_XS matrix–vector products during generation. It uses the original model weights and v3 attention kernel. In the 64K v3 GPU profile, these IQ4_XS calls took 25.3% of sampled GPU time. [GPU profile](../gpu-profile/README.md) · [Earlier kernel experiments](../iq4-activations/README.md)

| Window | HIP v3 copy | v3.1 copy | HIP v3 coding | v3.1 coding |
|---|---:|---:|---:|---:|
| 64K | 92.54 | 93.72 | 79.42 | 80.57 |
| 128K | 80.48 | 81.51 | 71.78 | 72.71 |

Rates are generated tok/s. Each window had two v3 and two v3.1 server sessions, running in opposite orders between windows. Each session restored the same checkpoint and ran three 512-token copy requests and four coding tasks. Copy and coding rates pool output steps after the first token over server generation time. GPU clock variation matters when interpreting small differences. [Every server timing and answer](model-results.json) · [Summary](summary.json)

## Quality

At both windows the four full coding answers and all six copies per build matched byte for byte on the shared checkpoint. Each session passed 290/290 hidden coding cases. The five pre-sampling log probabilities and corresponding token IDs were identical at 192/192 positions per window. The released HIP library matched all 74 operator cases across target and draft weight shapes at four and five columns in two separate candidate processes. [Operator checks](operator-results.json) · [Token probabilities](token-probabilities.json)

On its own freshly processed 63,200-token and 128,000-token prompts, v3.1 reached 560.7 and 404.2 input tok/s, respectively. Each cold run passed all 290 coding cases and the incident handoff. With thinking disabled, it passed 0/8 exact JSON tasks at 64K and 1/8 at 128K. With thinking enabled it passed 8/8 at each window using the same saved thinking checkpoints as the published v3 suite.

## Run on the benchmark workstation

```sh
cd outputs
sha256sum -c rdna3-decode-v3.1.sha256
tar --zstd -xf rdna3-decode-v3.1.tar.zst
./rdna3-decode-v3.1/fast-128 --ctx-size 131072
```

Use `65536` for a 64K window. The launcher expects the original fast-128 model profile, ROCm and jemalloc. To select the v3 IQ4_XS path inside this build, set `GGML_RDNA3_IQ4_PANEL=0`. The source patch targets llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. [Combined patch](llama-gfx1100.patch) · [Build configuration](../rdna3-decode-v2/README.md#reproduction)

Reproduce the shared-prefix and cold-prefix comparisons using new output directories. Repeat with `--window 128` for the larger context.

```sh
python3 -B bench/compare.py /tmp/v31-shared-64 --window 64 --repeat 3 --probabilities
python3 -B bench/compare.py /tmp/v31-cold-64 --window 64 --own-prefix --expanded
python3 -B bench/compare.py /tmp/v31-thinking-64 --window 64 --reason --expanded
```
