# Five-query IQ4_XS weight layout on gfx1100

The fastest layout reduced the sum of six projection times from **445.72 to 437.02 µs (1.95%)** on the RX 7900 XT. All 30 process runs produced the same SHA-256 over all six output tensors. These are isolated `MUL_MAT` measurements. HIP v2 remains the measured serving baseline. [Per-tensor medians](summary.json) · [Run order, timings and output hashes](runs.json)

Six representative tensors came directly from the Qwen3.8-27B UD-IQ4_XS GGUF. Each graph multiplies one tensor by five fixed activation columns and uses llama.cpp’s normal Q8 activation quantizer. Each process rotates over the six projections for 16 warmups and 89 measured calls per tensor. Times include dispatch and synchronization. The summary takes the median across processes for each shape and then sums the six medians. The sum weights each shape once. The screen brackets three orders of eight experimental modes with stock controls.

The kernel packs four adjacent 256-weight blocks together, separating scale metadata from weight codes. Every block still occupies 136 bytes. Modes 1–4 launch four wave32s per workgroup and modes 5–8 launch eight. Within each group of four, the choices are one row or eight interleaved rows, each with contiguous four-word vectors or four stripes of lane words. Mode 3 won with eight interleaved rows, vector loads and four waves. Repacking preserves quantized values. The benchmark allocates a second test buffer and zeros the original weights, which makes an accidental fallback visible. [HIP and dispatch patch](experiment.patch) · [Packing and operator harness](bench.cpp)

## Reproduce

Start with llama.cpp at `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` and set `LLAMA`, `EXPERIMENT` and `MODEL` to absolute paths to that checkout, this directory, and the target GGUF. Use a separate build for this single-threaded benchmark registration. Apply the release patch first if comparing with its complete build.

```sh
git -C "$LLAMA" apply "$EXPERIMENT/../rdna3-decode-v2/llama-gfx1100.patch"
git -C "$LLAMA" apply "$EXPERIMENT/experiment.patch"
build="$LLAMA/build-iq4"
cmake -S "$LLAMA" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  '-DGGML_CUDA_FA_QUANTS=f16-f16;q5_0-q4_0' -DGGML_HIP_RCCL=OFF
cmake --build "$build" --target ggml-hip -j 6
g++ -O3 -std=c++17 "$EXPERIMENT/bench.cpp" -I"$LLAMA/ggml/include" -L"$build/bin" \
  -Wl,-rpath,"$build/bin" -lggml-hip -lggml-base -o "$build/bench"
LD_PRELOAD=/usr/lib/libjemalloc.so.2 python3 "$EXPERIMENT/screen.py" "$build/bench" "$MODEL" /tmp/iq4-layout-results
```
