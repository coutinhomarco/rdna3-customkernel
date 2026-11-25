# Where v3.1 spends GPU time during answer generation

Quantized weight matrix–vector products still took the largest share at both windows. Native attention including its merge grew from **42.36 ms at 64K** to **83.75 ms at 128K** in these samples. Each trace sampled 16,384 kernel launches during a 512-token copy on the corresponding restored long prefix. Times sum HIP events with graph capture disabled. The [paired serving measurements](../../rdna3-decode-v3.1/README.md) used normal graph execution.

| Family | 64K ms (% of sample) | 128K ms (% of sample) |
|---|---:|---:|
| Quantized weight matvec | 195.53 (55.1%) | 198.15 (49.5%) |
| Native attention | 38.99 (11.0%) | 77.10 (19.3%) |
| Q8 activation quantization | 25.37 (7.1%) | 25.68 (6.4%) |
| Row gathers, scatters, copies and concatenation | 23.73 (6.7%) | 23.98 (6.0%) |
| RMSNorm | 17.97 (5.1%) | 18.20 (4.5%) |
| Elementwise binary operations | 15.63 (4.4%) | 15.88 (4.0%) |
| Activations and scaling | 13.19 (3.7%) | 13.34 (3.3%) |
| Other kernels | 10.17 (2.9%) | 10.31 (2.6%) |
| Gated delta and state-space convolution | 8.46 (2.4%) | 8.50 (2.1%) |
| Native attention merge | 3.37 (1.0%) | 6.65 (1.7%) |
| Other attention | 1.68 (0.5%) | 1.74 (0.4%) |
| Draft top-k | 0.79 (0.2%) | 0.80 (0.2%) |
| Total | 354.89 (100.0%) | 400.32 (100.0%) |

The IQ4_XS projections and their activation packing were dispatched at both widths. The following weight formats are components of the matrix–vector row. Percentages still use the full GPU sample. [64K counts and timings](64.json) · [128K counts and timings](128.json)

| Weight format | 64K ms (% of sample) | 128K ms (% of sample) |
|---|---:|---:|
| IQ4_XS | 89.53 (25.2%) | 90.35 (22.6%) |
| Q5_K | 31.39 (8.8%) | 31.83 (8.0%) |
| Q4_K | 29.10 (8.2%) | 29.80 (7.4%) |
| IQ3_S | 18.68 (5.3%) | 18.99 (4.7%) |
| IQ3_XXS | 9.59 (2.7%) | 9.77 (2.4%) |
| Q8_0 | 7.98 (2.2%) | 8.03 (2.0%) |
| IQ2_S | 3.22 (0.9%) | 3.25 (0.8%) |
| Q6_K | 2.01 (0.6%) | 2.02 (0.5%) |
| Q3_K | 1.87 (0.5%) | 1.92 (0.5%) |
| IQ2_XS | 1.07 (0.3%) | 1.08 (0.3%) |
| IQ4_NL | 0.60 (0.2%) | 0.60 (0.2%) |
| Q2_K | 0.49 (0.1%) | 0.49 (0.1%) |

The recorded launch streams include the grid, block size, kernel symbol and elapsed milliseconds. Each trace covers part of one generation request. [64K events](64-events.txt.gz) · [128K events](128-events.txt.gz) · [Summarizer](../summarize.py)

## The feed-forward gate and up projections

The four- and five-column IQ4_XS gate and up projections followed immediately by SwiGLU account for **37.88 ms at 64K (10.7% of the total)** and **38.28 ms at 128K (9.6%)**, including the two packs. Both captures contain 186 complete five-launch sequences, 31 at four columns and 155 at five. Each projection emits 17,408 rows. The two products alone took 33.61 and 33.95 ms in the respective traces. These sequences are the subset targeted by feed-forward fusion. The broader quantized matvec figure includes many other projections. [Per-stage totals](ffn.json) · [Event pattern and counting script](profile_ffn.py)

| Component of those 186 groups | 64K GPU ms | 128K GPU ms |
|---|---:|---:|
| First activation pack | 1.39 | 1.41 |
| First IQ4_XS projection | 17.59 | 17.76 |
| Second activation pack | 1.39 | 1.40 |
| Second IQ4_XS projection | 16.01 | 16.20 |
| SwiGLU | 1.49 | 1.52 |
