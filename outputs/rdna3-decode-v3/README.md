# RX 7900 XT native decode kernels, v3

This build adds HIP weight projection kernels to the v2 attention implementation. It uses the same target GGUF, draft GGUF, quantized KV cache and four-token DFlash2 configuration. The launcher reads the original fast-128 profile and selects ROCm0 for both models. [Projection source and operator experiments](../weight-projections/README.md) · [v2 attention kernel](../rdna3-decode-v2/README.md)

| Window | Build | Fresh input tok/s | Identical-answer tok/s | Coding tok/s | Hidden coding cases | Thinking questions |
|---|---|---:|---:|---:|---:|---:|
| 64K | v2 | 560.7 | 89.75 | 76.67 | 290/290 | 2/2 |
| 64K | v3 | 560.2 | 92.71 | 79.46 | 290/290 | 2/2 |
| 128K | v2 | 404.4 | 77.88 | 69.43 | 290/290 | 2/2 |
| 128K | v3 | 403.7 | 80.62 | 71.78 | 290/290 | 2/2 |

The v2 generation figures pool eight 512-token copy replies and two sets of four open-ended coding tasks in control runs on either side of the prototype. The v3 row uses the final packaged binary, four copies and one set of the same four coding tasks. All used the same restored prefix for each context size. Rates pool output steps after the first token over server generation time. The v2 prefill and thinking figures come from the v2 release. The v3 fresh runs processed 63,200 and 128,000 tokens with zero cached input and saved a new prefix from each run. [Raw requests, answers and timings](model-results.json) · [Summary](summary.json)

## Answer quality

At 64K, 4/4 full coding answers matched the v2 control byte for byte from the shared prefix. All five reported token IDs and their pre-sampling log probabilities matched at 192/192 common-history positions. The run from v3’s own fresh prefix passed 290/290 hidden coding cases. On eight additional structured-answer tasks with thinking disabled, v2 passed 0/8 and fresh v3 passed 0/8. The incident handoff passed 1/1 on v2 and 1/1 on fresh v3.

At 128K, 4/4 full coding answers matched the v2 control byte for byte from the shared prefix. All five reported token IDs and their pre-sampling log probabilities matched at 192/192 common-history positions. The run from v3’s own fresh prefix passed 290/290 hidden coding cases. On eight additional structured-answer tasks with thinking disabled, v2 passed 1/8 and fresh v3 passed 1/8. The incident handoff passed 1/1 on v2 and 1/1 on fresh v3.

The structured-answer grader requires an exact JSON value and shape. At 64K, some failures had the requested values inside an object where the fixture expected a list or scalar. Other answers contained substantive errors, including invoice amounts. The two reported reasoning questions enable thinking and have a separate 2,048-token budget. [Probability captures](token-probabilities.json) · [Grader and fixture](../rdna3-decode-v2/bench)

## Kernel and controls

Each wave32 computes four output rows on the Q5_K vocabulary projection, or two on eligible Q4_K, Q5_K, IQ3_S and IQ3_XXS matrices. The kernel keeps independent FP32 accumulators per row while reusing activation loads. The workgroup has four waves. Matrix strides, dtype, GPU, batch dimensions and fusion state are checked before dispatch. The existing ggml kernel handles ineligible calls. The release library matched the v2 output hashes on all 74 four- and five-column model/shape cases in two final candidate processes. [Release-library operator checks](operator-results.json) · [Complete llama.cpp patch](llama-gfx1100.patch)

## Run on the benchmark workstation

```sh
cd outputs
sha256sum -c rdna3-decode-v3.sha256
tar --zstd -xf rdna3-decode-v3.tar.zst
./rdna3-decode-v3/fast-128 --ctx-size 131072
```

Use 65536 for a 64K window. Set `GGML_RDNA3_PROJECTION=0` to run the stock weight kernels while keeping v2 attention enabled. The host needs the installed fast-128 profile, model files, ROCm libraries and jemalloc. To build from source, apply this release’s combined patch to llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` and use the v2 CMake configuration. [Build configuration](../rdna3-decode-v2/README.md#reproduction) · [llama.cpp license](LLAMA-LICENSE)

To repeat the server checks on this host with the two release launchers, choose separate new output directories. The default compares both builds on the same restored prefix. The expanded run below scores each build from its own cold prefix.

```sh
python3 -B bench/compare.py /tmp/v3-64 --window 64 --repeat 4 --probabilities
python3 -B bench/compare.py /tmp/v3-128 --window 128 --repeat 4 --probabilities
python3 -B bench/compare.py /tmp/v3-fresh-64 --window 64 --own-prefix --expanded
python3 -B bench/compare.py /tmp/v3-fresh-128 --window 128 --own-prefix --expanded
python3 -B bench/compare.py /tmp/v3-reason-64 --window 64 --reason
python3 -B bench/compare.py /tmp/v3-reason-128 --window 128 --reason
```
