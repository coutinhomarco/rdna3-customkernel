# RX 7900 XT GPU time during 64K answer generation

Quantized weight matrix–vector products took **204.35 ms (56.1%)** on HIP v2 and **196.46 ms (55.2%)** on HIP v3. IQ4_XS remained the largest individual weight format at **89.98 ms (25.3%)** on v3. The shipped projection kernels reduced Q5_K time by 3.64 ms and Q4_K time by 3.13 ms in these captures. [v3 serving benchmarks and answer-quality results](../rdna3-decode-v3/README.md)

Each trace samples 16,384 HIP kernel launches on the same restored 63,200-token prompt and deterministic 512-token copy request, with a warmed replay and HIP graph capture disabled. Times sum GPU events around individual launches. Per-launch instrumentation changes scheduling. Totals were 364.27 ms for v2 and 355.90 ms for v3. The released throughput figures use normal server execution. [v2 event stream](v2-events.txt.gz) · [v3 event stream](v3-events.txt.gz)

## Contribution to sampled GPU time

| Kernel family | v2 ms | v2 share | v3 ms | v3 share |
|---|---:|---:|---:|---:|
| Quantized weight matvec | 204.35 | 56.1% | 196.46 | 55.2% |
| Native attention | 39.47 | 10.8% | 39.06 | 11.0% |
| Q8 activation quantization | 25.56 | 7.0% | 25.43 | 7.1% |
| Row gathers, scatters, copies and concatenation | 23.86 | 6.5% | 23.85 | 6.7% |
| RMSNorm | 17.75 | 4.9% | 17.90 | 5.0% |
| Elementwise binary operations | 15.64 | 4.3% | 15.65 | 4.4% |
| Activations and scaling | 13.05 | 3.6% | 13.06 | 3.7% |
| Other kernels | 10.27 | 2.8% | 10.22 | 2.9% |
| Gated delta and state-space convolution | 8.46 | 2.3% | 8.46 | 2.4% |
| Native attention merge | 3.38 | 0.9% | 3.34 | 0.9% |
| Other attention | 1.68 | 0.5% | 1.69 | 0.5% |
| Draft top-k | 0.80 | 0.2% | 0.79 | 0.2% |

## Quantized weight products by format

Both share columns use the total sampled GPU time as their denominator. Times include all observed activation column counts. The family totals above already include these rows.

| Weight format | v2 ms | v2 share | v3 ms | v3 share |
|---|---:|---:|---:|---:|
| IQ4_XS | 90.12 | 24.7% | 89.98 | 25.3% |
| Q5_K | 35.21 | 9.7% | 31.57 | 8.9% |
| Q4_K | 32.31 | 8.9% | 29.18 | 8.2% |
| IQ3_S | 19.35 | 5.3% | 18.77 | 5.3% |
| IQ3_XXS | 9.90 | 2.7% | 9.66 | 2.7% |
| Q8_0 | 7.99 | 2.2% | 7.99 | 2.2% |
| IQ2_S | 3.26 | 0.9% | 3.24 | 0.9% |
| Q6_K | 2.07 | 0.6% | 2.00 | 0.6% |
| Q3_K | 1.92 | 0.5% | 1.90 | 0.5% |
| IQ2_XS | 1.07 | 0.3% | 1.07 | 0.3% |
| IQ4_NL | 0.65 | 0.2% | 0.60 | 0.2% |
| Q2_K | 0.50 | 0.1% | 0.49 | 0.1% |

The compressed event files contain elapsed milliseconds, grid size, workgroup size and the kernel symbol for each launch. The summaries also identify each quantized format, activation-column count and stock or custom implementation. [v2 summary](v2.json) · [v3 summary](v3.json) · [Summarizer](summarize.py)

```sh
gzip -dc v3-events.txt.gz > /tmp/gfx1100-v3-events.txt
python3 summarize.py /tmp/gfx1100-v3-events.txt /tmp/gfx1100-v3.json
cmp v3.json /tmp/gfx1100-v3.json
```

The [prompt-processing trace](prefill/README.md) measures 1,463 newly evaluated tokens at each window and includes HIP module launches from dense matrix multiplication.

The [v3.1 decode profiles at 64K and 128K](v3.1/README.md) include the IQ4_XS activation pack and native matrix kernel.
