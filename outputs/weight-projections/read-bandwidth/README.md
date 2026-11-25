# Shader read bandwidth for the Q5_K vocabulary weights

The RX 7900 XT read the model’s 874,086,400-byte output matrix at **755.4 GB/s** with four vector loads per thread and **756.9 GB/s** with eight. The faster configuration took about **1.155 ms** per pass. The earlier five-column vocabulary projection took 1.412 ms at 64K and 1.410 ms at 128K, corresponding to **82% of the measured streaming rate** when counting the weight bytes once. A projection that attained the streaming reference would save about 0.26 ms per launch. This is a comparison with an actual shader on this workstation. The projection also reads activations, unpacks and scales weights, computes dot products and writes logits. Measuring their individual costs requires additional profiling. [Raw samples](runs.txt) · [Measurement inputs](results.json) · [Vocabulary kernel traces](../../gpu-profile/rdna3-isa/README.md)

Each wave used coalesced 16-byte loads and wrote one 32-bit XOR checksum. Every checksum matched a CPU calculation on the GGUF weights. The kernel configurations ran in order 4, 8, 8, 4, with eight warmups and seven timed batches of 32 launches per configuration per visit. Rates count input bytes. AMD specifies up to 800 GB/s external memory bandwidth and 80 MB of Infinity Cache on this card. [HIP source](stream.cpp) · [AMD RX 7900 XT specifications](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html)

With `LLAMA` set to the tested llama.cpp source checkout and `RUNTIME` set to the extracted context-tuned v2 runtime, compile and run from this directory.

```sh
/opt/rocm/llvm/bin/clang++ -O3 -std=c++17 -x hip --offload-arch=gfx1100 \
  --rocm-path=/opt/rocm -I"$LLAMA/ggml/include" stream.cpp -L"$RUNTIME" \
  -Wl,-rpath,"$RUNTIME" -lggml-base -L/opt/rocm/lib -lamdhip64 -o /tmp/stream-weights
LD_PRELOAD=/usr/lib/libjemalloc.so.2 /tmp/stream-weights "$TARGET_GGUF"
```
