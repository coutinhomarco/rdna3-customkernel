# IQ4_XS activation layout on gfx1100

The trial changes how llama.cpp writes its temporary quantized activations. With five activation columns, the selected layout reduced the sum of six synchronized projection times from **449.27 to 438.84 µs (2.32%)**. With four columns, the sum went from **435.80 to 431.01 µs (1.10%)**. All 38 benchmark processes matched the v3 control output bytes at their respective column counts. [Per-process measurements and hashes](operator-results.json) · [Per-shape medians](summary.json)

The quantizer packs each group of four signed activation bytes into an integer with wave shuffles. It stores the bytes and a half-rounded scale in a 1,024-feature tile. The dot kernel reads four-word vectors across neighboring lanes and decodes the original GGUF IQ4_XS weights once for all query columns. The activation scratch uses the same number of bytes as the ordinary Q8_1 buffer. The target model holds 233 IQ4_XS layer matrices across these six shapes. Weighting the five-column medians by those tensor counts gives 18.590 ms for v3 and 18.137 ms for the new layout. This weighted figure is an estimate derived from isolated calls. [Quantizer, matrix kernel and dispatch](iq4-panel.patch)

Eight modes vary workgroup size, vector layout and accumulator rows per wave. Mode 2 uses four wave32s in each workgroup, one weight row per wave and four-word activation vectors. The screen ran the eight modes in forward and reverse order with three control processes per width. Each process rotated through the six real weight tensors for 16 warmups and 89 measured ggml calls per tensor. Timing includes activation quantization, matrix multiplication and synchronization. [Benchmark harness](../weight-projections/bench.cpp) · [Screen runner](screen.py)

## Run the experiment

Apply the [HIP v3 patch](../rdna3-decode-v3/llama-gfx1100.patch) at llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` and save its runtime as the control. Apply `iq4-panel.patch` and rebuild as the candidate. Build the common benchmark with the [weight projection instructions](../weight-projections/README.md#reproduce). From this directory, supply absolute paths for each argument.

```sh
python3 screen.py --bench "$BENCH" --control "$V3_RUNTIME" --candidate "$PANEL_RUNTIME" \
  --model "$TARGET_GGUF" --out /tmp/iq4-panel-results
```

The environment variable `GGML_RDNA3_IQ4_PANEL=2` enables the selected variant on supported four- and five-column matrices in this research build.

## GPU time targeted during generation

In the 64K v3 generation trace, IQ4_XS took 89.98 ms across its matrix–vector calls. Of that, **75.27 ms** came from five activation columns and **14.71 ms** from four. Together they account for 25.3% of the 355.90 ms sampled on the GPU. All quantized weight formats together took 196.46 ms (55.2%). [Profile by format and column count](../gpu-profile/v3.json)

## Answer generation in the server

Two control and two candidate sessions ran at each window, with the order reversed between windows. Each session generated three 512-token copies and answered four coding questions. The two builds restored the same prefix, used four draft tokens and used the v3 attention path. Rates pool generated steps after the first token over server generation time. The six copy answers and all eight coding answers per build and window matched their counterparts byte for byte. Every session passed the same 290 hidden coding cases. [Complete session records](serving-results.json)

| Window | v3 copy tok/s | Panel copy tok/s | v3 coding tok/s | Panel coding tok/s |
|---|---:|---:|---:|---:|
| 64K | 93.39 | 94.73 | 80.18 | 81.34 |
| 128K | 80.70 | 81.95 | 71.72 | 73.09 |

The gains ranged from 1.4% to 1.9% on these two generation workloads. They were measured in the experimental binary with mode 2 selected.

A separate 128K server run recorded both the new activation pack and the four- and five-column IQ4_XS dot kernels. [Observed launch symbols](dispatch.txt)

A follow-up check of the frozen decode candidate used the same saved prefix as v3. At each window, the four full coding answers matched byte for byte and passed 290 hidden cases. All five token IDs and their reported log probabilities matched at each of 192 positions per window. [Matched-answer and probability hashes](candidate-quality.json)
