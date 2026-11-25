# RDNA 3 instruction analysis for the RX 7900 XT

The largest family in the combined candidate’s complete decode cycles is quantized weight matrix–vector multiplication. It took 27.52 ms (47.7%) at 64K and 27.65 ms (42.8%) at 128K. We compared the saved kernel traces, compiled gfx1100 machine code and AMD’s architecture documentation to narrow the choice of the next experiment. All observations here use existing data. [Per-cycle GPU breakdown](../cycles/README.md) · [AMD RDNA 3 instruction set](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf)

## What the IQ4_XS code actually executes

The analyzed device code object occurs byte for byte inside the packaged HIP library. Each 128-thread workgroup has four wave32s, one output weight row per wave. Each wave decodes its four-bit codebook indices and reuses the result across four or five token columns. The compiler emits native signed packed dot products and 128-bit vector loads. It reports zero vector and scalar register spills in both variants. The counts below are static instruction sites. [Machine-code metadata and counts](measurements.json) · [Four columns](iq4-4-columns.asm) · [Five columns](iq4-5-columns.asm)

| Token columns | VGPRs per lane | Packed dot instructions | Cross-lane DS permutes | 128-bit global loads |
|---:|---:|---:|---:|---:|
| 4 | 73 | 32 | 20 | 9 |
| 5 | 83 | 40 | 25 | 11 |

The 32-lane execution mode and packed integer arithmetic follow AMD’s hardware design. The number of rows assigned to a wave and the activation layout were selected by timing real model shapes. Five subsequent alternatives to the column assignment all lost in aggregate at both widths. Achieved occupancy, cache hits and instruction stall cycles remain unmeasured for these HIP kernels. [AMD occupancy guide](https://gpuopen.com/learn/occupancy-explained/) · [Activation layout measurements](../../iq4-activations/README.md) · [Column assignment results](../../iq4-columns/README.md)

## A specific next hypothesis

After the tile loop, the five-column kernel has five independent FP32 sums. For each column, the existing code reduces 32 lanes in five XOR steps. The assembly repeatedly issues a cross-lane permute, waits for it, and adds the result. The proposed variant would interleave independent columns at each reduction step so that several permutes can be outstanding before their results are consumed. It would retain the original XOR order (16, 8, 4, 2, 1) and the FP32 addition order within each column. This changes instruction scheduling without changing the model’s numerical algorithm. [Five-column assembly](iq4-5-columns.asm) · [Existing weight and activation code](../../iq4-activations/iq4-panel.patch)

The first test of that hypothesis is static. Compare the emitted wait placement, register allocation and spill counts. A useful prediction for a later hardware test is a larger relative gain on the 5,120-feature rows than on 17,408-feature rows, because the reduction happens once per output row and the longer rows do more work in the tile loop. The existing benchmark rotates through six real model tensors. Measure each shape and require matching output bytes, then check generated answers and wall-clock throughput at both windows. Timing could still favor the existing schedule if the kernel hides those waits or the extra live values reduce occupancy. [Shape benchmark](../../weight-projections/bench.cpp) · [AMD RDNA performance guide](https://gpuopen.com/learn/rdna-performance-guide/)

The offline experiment has since reproduced the released instruction bytes and compiled three candidate schedules. The native variant removed the reduction’s data-share permutes at unchanged register counts. [Patches, compiled instruction counts and symbolic verification](../../iq4-columns/reduction/README.md)

## A separate bandwidth check for the vocabulary projection

The large five-column Q5_K vocabulary projection covers 248,320 rows of 5,120 weights. Its encoded weight matrix occupies 874,086,400 bytes. Ten existing launches per window averaged 1.412 ms at 64K and 1.410 ms at 128K, or approximately 619 and 620 GB/s when counting the encoded weights once per launch. The RX 7900 XT has 80 MB of Infinity Cache and a published peak GDDR6 bandwidth of 800 GB/s. The weight matrix alone is over ten times the cache capacity. The byte-rate estimate excludes activation, output and cache traffic. Hardware counters or a controlled read-bandwidth comparison would be needed to establish the actual DRAM bottleneck. [Measurement inputs](measurements.json) · [Earlier vocabulary projection implementation](../../weight-projections/README.md) · [AMD RX 7900 XT specifications](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html)

A subsequent streaming shader read this exact matrix at 756.9 GB/s. The historical Q5_K projection reached approximately 82% of that measured rate on both windows. [Hardware bandwidth experiment](../../weight-projections/read-bandwidth/README.md)
