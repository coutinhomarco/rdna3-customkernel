# Wave32 staging of IQ4_XS prompt weights

The fastest of three custom gfx1100 weight loaders was slightly slower than the existing one at all three prompt batch sizes. The four-word loader took 149.54 ms versus 147.47 ms at 256 tokens, and 272.98 ms versus 271.50 ms at 512. All three produced bit-identical results across six weight shapes, two activation seeds and three widths. The serving build keeps the existing loader. [Results by tensor](summary.json) · [Per-process output hashes](runs.json)

| Prompt tokens per call | Standard loader | One word per lane | Two words per lane | Four words per lane |
|---:|---:|---:|---:|---:|
| 183 | 116.04 | 207.03 | 158.12 | 116.51 |
| 256 | 147.47 | 228.64 | 183.59 | 149.54 |
| 512 | 271.50 | 397.35 | 326.27 | 272.98 |

Each lane reads one, two or four packed 32-bit weight words. It decodes the low and high nibbles into signed bytes and stores them in workgroup memory for the existing integer matrix instructions. The same loop writes one floating-point scale per group of 32 weights. With four words per lane, one wave stages four rows. The arithmetic after staging uses the original implementation. The table weights synchronized operator medians by the model’s 233 IQ4_XS matrices. [Kernel patch](wave-loader.patch) · [Shape counts and measurement method](../README.md)

## Reproduce

Apply the patch on top of the pinned HIP v3 source. Build three candidate HIP runtimes with the CMake HIP compiler flag `-DIQ4_PROMPT_WORDS=1`, `2` and `4`, preserving the gfx1100 configuration. Keep separate runtime directories for the candidates and an ordinary v3 build for the control. Compile the [benchmark harness](../bench.cpp) using the command in the parent directory, then run the screen with absolute paths.

```sh
python3 screen.py --bench /tmp/gfx1100-prompt-bench --control "$CONTROL" --wave1 "$WAVE1" \
    --wave2 "$WAVE2" --wave4 "$WAVE4" --model "$TARGET_GGUF" --out /tmp/gfx1100-wave-loads
```
