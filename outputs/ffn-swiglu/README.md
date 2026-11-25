# Fused IQ4_XS gate, up and SwiGLU on the RX 7900 XT

The prototype packs the shared activation once. A second gfx1100 HIP kernel reads both IQ4_XS matrices, computes both projections and writes only the final `SiLU(gate) * up` output. In the fastest tested configuration, two wave32s cooperate on each output row. One computes the gate, the other computes the up projection. The gate wave shares one FP32 value per column through workgroup memory. Each workgroup has eight waves and finishes four rows. The five-column specialization uses 85 VGPRs per lane, 80 bytes of workgroup memory and zero compiler-reported spills. [Source patch against v3.1](fused-iq4-swiglu.patch) · [Compiler resource counts](compiler-resources.json)

| Speculative query columns | v3.1 | Shared pack, separate products | Fused products and SwiGLU | Time saved vs v3.1 |
|---:|---:|---:|---:|---:|
| 4 | 179.64 µs | 176.07 µs | 160.33 µs | 10.7% |
| 5 | 182.34 µs | 178.94 µs | 162.22 µs | 11.0% |

The table averages synchronized ggml operator times from target layers 21, 39 and 55. Every tested configuration and seed emitted exactly the same FP32 output bytes as v3.1. The test used two independent activation seeds and both speculative widths. Eight graphs per combination covered eligible pairs, reversed graph ordering, distinct activations, mixed weight types and a separately observable gate output. The last graph also checked the bytes of that intermediate result. Each process rotated through the graphs for 12 warmup rounds and 55 timed rounds. The control ran at both ends of each sequence, and the second seed reversed the candidate order. [All graph timings and output hashes](runs.json) · [Per-layer summary](summary.json) · [Five-column HIP dispatch](dispatch-5-4.txt)

The matching pack, projection and activation launches together took 10.7% of the 64K v3.1 GPU sample and 9.6% at 128K. The operator timing above includes CPU submission and synchronization. Full-model throughput requires a separate serving measurement. [Sampled GPU breakdown](../gpu-profile/v3.1/README.md#the-feed-forward-gate-and-up-projections)

The compiled five-column kernel contains 40 signed packed-byte dot-product instructions (`v_dot4_i32_i8`) in its unrolled five-column loop and a single workgroup barrier. Its vector loads include 128-bit global reads. These are static instruction counts from the gfx1100 code object. [Five-column kernel disassembly](gfx1100-five-column.asm)

## Reproduce

Prepare three builds from the pinned [v3.1 release](../rdna3-decode-v3.1/README.md). Use the v3.1 source for the control. Apply the [pack-sharing patch](../projection-reuse/share-input.patch) to the second tree, and this directory’s `fused-iq4-swiglu.patch` to the third tree. The build, model profile and device settings should match across all three. On the test machine the ROCm runtime requires jemalloc preloaded.

```sh
g++ -O3 -std=c++17 bench.cpp -I"$LLAMA/ggml/include" -L"$CONTROL" -Wl,-rpath,"$CONTROL" \
    -lggml-hip -lggml-base -o /tmp/gfx1100-swiglu
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include observe.cpp \
    -L/opt/rocm/lib -lamdhip64 -ldl -o /tmp/gfx1100-swiglu-observe.so
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 screen.py --bench /tmp/gfx1100-swiglu \
    --model "$TARGET_GGUF" --control "$CONTROL" --sharing "$SHARING" --candidate "$CANDIDATE" \
    --observer /tmp/gfx1100-swiglu-observe.so --out /tmp/gfx1100-swiglu-results
```

Set `GGML_RDNA3_SWIGLU=4` on the patched server for the eight-wave configuration. Modes 1 and 2 assign both products to one wave, with four and two waves per workgroup respectively. Mode 3 assigns one wave per matrix and uses four waves per workgroup. Mode 0 selects the v3.1 path.
