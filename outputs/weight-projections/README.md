# Weight projections on the Radeon RX 7900 XT

The Q5_K vocabulary projection takes five 5,120-element activation columns and produces five sets of 248,320 logits. Processing four independent output rows per wave reduced its synchronized ggml operator time from **2.127 ms to 1.603 ms**. For four activation columns, the time fell from **1.770 ms to 1.395 ms**. The float outputs matched HIP v2 byte for byte. [Per-process measurements and output hashes](experiments/wave-runs.json)

The kernel keeps the original weight format, integer dot products and per-row summation order. Four wave32s form a workgroup. Each wave reuses the same activation values across several rows while holding their separate partial sums in registers. Two rows per wave worked better on the smaller Q4_K, Q5_K, IQ3_S and IQ3_XXS projections. The selected code targets dense, single-device, four- and five-column operations on gfx1100. Small matrices and other formats use the stock dispatch. Set `GGML_RDNA3_PROJECTION=0` to disable it. [Selected source patch](gfx1100-projections.patch)

## Experiments

The first screen compared 11 layouts on 16 named target and draft matrices with five activation columns. Staging preprocessed Q8 activation values in GPU shared memory slowed the vocabulary projection to 2.54–3.12 ms. Four waves with four accumulator rows per wave, keeping activations in registers, took 1.607 ms against a 2.131 ms control. Each of the 25 processes produced the same output bytes as its control. [First screen](experiments/shared-activation-runs.json) · [HIP kernels](experiments/shared-activations.patch)

The broader screen covered 29 distinct target shapes and eight draft shapes at each width, for 74 model/width/shape cases per process. The seven variants were tested in forward and reverse order with three interleaved controls. Every output buffer matched the control in all 17 processes. In particular, using more accumulator rows slowed several IQ4_XS shapes. The selected dispatch keeps the stock IQ4_XS kernel. Each process rotated through tensors, using 16 warmups and the median of 89 timed ggml calls per tensor, including activation quantization and synchronization. [Second screen](experiments/wave-runs.json) · [Seven workgroup configurations](experiments/waves.patch)

## Reproduce

Use llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` with the HIP v2 patch and build configuration. Save its runtime as the control, then apply one of this directory’s three patches and build the candidate. The two experimental patches are independent alternatives to the selected patch. The GGUF files are supplied separately. [HIP v2 build instructions](../rdna3-decode-v2/README.md#reproduction)

In the example below, `LLAMA` is the checkout, `EXP` is this directory, and `CONTROL` and `CANDIDATE` are the two directories containing the built HIP libraries. Use absolute paths.

```sh
git -C "$LLAMA" apply "$EXP/gfx1100-projections.patch"
cmake --build "$LLAMA/build-native" --target llama-server -j 6
g++ -O3 -std=c++17 "$EXP/bench.cpp" -I"$LLAMA/ggml/include" -L"$CONTROL" \
  -Wl,-rpath,"$CONTROL" -lggml-hip -lggml-base -o /tmp/projection-bench
python3 "$EXP/screen.py" --bench /tmp/projection-bench --control "$CONTROL" \
  --candidate "$CANDIDATE" --target "$TARGET_GGUF" --draft "$DRAFT_GGUF" \
  --out /tmp/projection-results --mode-env GGML_RDNA3_PROJECTION --modes 0 1 1 0
```

For the seven-variant screen, use `experiments/waves.patch` and the default modes. For the first screen use `experiments/shared-activations.patch`, `--mode-env GGML_GFX1100_KFIVE --subset k-five --columns 5 --modes 0 1 2 3 4 5 6 7 8 9 10 11 0 11 10 9 8 7 6 5 4 3 2 1 0`.
