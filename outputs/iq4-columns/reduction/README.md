# IQ4_XS reduction scheduling on gfx1100

An offline compile found a way to remove the data-share permutes and their waits from the final 32-lane reduction of the IQ4_XS weight kernel. In the five-column specialization, the released kernel has 25 data-share permutes, with a full LGKM wait after each one. The native variant emits five cross-row register permutes and 20 within-row DPP moves. The compiler reports 83 vector registers per lane and zero spills for both. The native variant has since run on the RX 7900 XT, including real model weights, matched generation and fresh long-context quality tests. [Hardware results](../../weight-projections/wave-reduce/README.md) [All compiler measurements](results.json) · [Architecture and serving profile](../../gpu-profile/rdna3-isa/README.md)

The 171 calls to this particular projection kernel accounted for **9.35 of 57.66 ms at 64K** and **9.39 of 64.55 ms at 128K** per complete cycle of the previously profiled exact-copy workload. The edited reduction runs once after each row's tile loop. Its individual contribution to those milliseconds is unknown. [Recorded GPU cycles and raw traces](../../gpu-profile/cycles/README.md)

## Compiled instructions

Each pair of numbers is for four / five token columns. A full LGKM wait is an instruction with `lgkmcnt(0)`; partial waits specify a positive count. Counts cover the disassembled instructions from the first cross-lane reduction permute to the end of the kernel. The instruction totals in the last column cover the entire compiled kernel. Instruction counts measure code generation. Instruction latency, cache behavior and overlap determine elapsed time on hardware.

| Reduction | Data-share permutes | Full LGKM waits | All LGKM waits | Branches guarding stores | Static instructions, whole kernel |
|---|---:|---:|---:|---:|---:|
| Released | 20 / 25 | 20 / 25 | 20 / 25 | 4 / 5 | 335 / 373 |
| Interleaved columns | 20 / 25 | 7 / 6 | 12 / 15 | 1 / 1 | 303 / 341 |
| DPP within each half wave | 4 / 5 | 1 / 2 | 2 / 3 | 1 / 1 | 301 / 337 |
| Native cross-row and within-row | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 284 / 322 |

The baseline and all three candidates retained 73 / 83 VGPRs, 26 / 30 SGPRs, 32 / 40 packed integer dot-product instruction sites, and zero compiler-reported spills. The baseline recompile reproduced every instruction byte of both shipped dot kernels. The compiler was AMD Clang 24.0.0git at `d6f6cb691863e9258034ab48c1dfce21689d5606`. The builds used one low-priority CPU core, an explicit gfx1100 target and a private device directory without GPU devices.

## Why the native variant is the first candidate for a hardware test

During the five-column dot product a wave accumulates five independent sums. The original kernel completes the five lane exchanges for one column before finishing the next. Interleaving columns allows the compiler to issue several independent lane exchanges, while retaining the sequence of FP32 additions in each column. The second variant uses DPP within 16-lane rows and keeps a data-share permute for the cross-row exchange. [Interleaving patch](interleaved.patch) · [Mixed-permute patch](dpp.patch)

The native variant uses `v_permlanex16_b32` with identity lane selectors to exchange the two halves of the wave. It then uses `row_xmask` with offsets 8, 4, 2 and 1 inside each half. All lane exchanges precede the instruction narrowing execution for the stores. In this compile the reduction still pays for register moves, FP32 additions and scheduling dependencies. The shorter-input projections are of particular interest because their tile loops do less work before the same final reduction. [Native patch](native.patch) · [Four-column assembly](native-4.asm) · [Five-column assembly](native-5.asm) · [AMD RDNA 3 ISA](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content) · [LLVM DPP operand semantics](https://llvm.org/docs/AMDGPUModifierSyntax.html)

A CPU-side symbolic check follows the emitted native epilogue from the tile-loop exit. It tracks lane values through the register moves, both instructions in each dual-issue bundle, permutes, FP32 adds and lane-zero stores. Each of the nine stored values across the two specializations contains all 32 input lanes of a distinct accumulator, with exactly the same ordered 31-add expression as the source XOR tree. Altering either the cross-row selectors or the within-row mask caused the check to fail. The check covers the reduction dataflow. The full matrix operation, output addresses, numerical results on the GPU and end-to-end answers still need execution tests. [Symbolic checker](verify_tree.py)

## Reproduce offline

Start from the [combined source patch](../../context-tuned-v2/llama-gfx1100.patch) applied to llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. The three experiment patches are independent alternatives against that source. Compile the `ggml/src/ggml-cuda/mmvq.cu` translation unit with the project's Release HIP compiler flags and explicit `--offload-arch=gfx1100`. A configured build with `CMAKE_EXPORT_COMPILE_COMMANDS=ON` contains the command for this unit. Analyzing its object requires Python 3, `llvm-objdump` and `llvm-readobj`. The inspector reads the ELF and Clang offload bundle from disk.

```sh
python3 inspect_object.py /path/to/mmvq.cu.o /tmp/rdna-iq4-isa --llvm /opt/rocm/llvm/bin
python3 verify_tree.py 4 native-4.asm
python3 verify_tree.py 5 native-5.asm
```

For the eventual hardware comparison, the existing projection benchmark measures six model tensors at each width and records output hashes. The matched server benchmark measures complete coding answers, copies and token distributions at both context sizes. [Projection harness](../../weight-projections/bench.cpp) · [Matched serving benchmark](../../context-tuned/README.md#reproduce)
