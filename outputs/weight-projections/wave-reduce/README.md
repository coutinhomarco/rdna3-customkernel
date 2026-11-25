# Wave32 reductions for RX 7900 XT weight projections

This experimental HIP backend changes the final sum across the 32 lanes of a wave. It exchanges registers across the two 16-lane rows with `v_permlanex16_b32`, then exchanges values inside each row using DPP `row_xmask`. The FP32 additions retain their original order. The backend offers separate switches for the IQ4_XS matrix–vector kernel, the multi-row quantized matrix–vector kernels, and the split-wave IQ4_XS SwiGLU kernel. [Source patch against context-tuned v2](wave-reduce.patch)

In a four-process control/candidate/candidate/control screen on a Radeon RX 7900 XT, all 74 target and draft model/column/shape combinations produced byte-identical outputs in every process. Each process took the median of 89 synchronized ggml measurements per matrix after 16 warmups. For the 248,320-row Q5_K output matrix, the five-column operator averaged 1.683 ms in the two controls and 1.675 ms with native reductions. The four-column operator clocked 1.440 ms and 1.444 ms respectively. The screen includes unchanged fallback kernels. [Timings by shape and output hashes](projections.json.gz)

The two-window GPU event traces contain five complete speculative cycles per mode. At 128K, enabling native reductions moved the IQ4_XS projection from 9.355 to 9.301 ms per cycle, the multi-row projections from 14.339 to 14.163 ms, and split-wave SwiGLU from 5.209 to 5.226 ms. [Cycle times by family](cycles.json)

## Machine code

We checked both four- and five-column kernels, including four-row vocabulary projections and two-row Q4_K, Q5_K, IQ3_S and IQ3_XXS projections. Across 14 compiled kernels, all 126 tested accumulators retained the same ordered 31-add, 32-lane reduction tree. Register counts and local memory allocations matched the controls, with zero compiler-reported spills. Split SwiGLU retained the shared-memory gate handoff between waves. Ten control kernels exactly reproduced the released instruction encodings. The four IQ3 controls changed one PC-relative address literal to reach tables with identical bytes. [Compiler measurements and table hashes](instructions.json.gz) · [Native disassemblies](native-assembly.json.gz) · [Tree checks](tree-checks.json) · [Symbolic checker](../../iq4-columns/reduction/verify_tree.py)

## Reproduce

Use a separate copy of the extracted context-tuned v2 runtime. From the repository root, the following commands reconstruct the candidate for this workstation. The launcher reads the installed fast-128 model settings. [Base archive and checksum](../../context-tuned-v2/README.md) · [Backend SHA-256 identities](binaries.json)

```sh
lab=$(mktemp -d)
(cd outputs && sha256sum -c rdna3-context-tuned-v2.sha256)
tar --zstd -xf outputs/rdna3-context-tuned-v2.tar.zst -C "$lab"
pkg="$lab/rdna3-context-tuned-v2"
lib="$pkg/runtime/libggml-hip.so.1.0.0"
zstd -d --patch-from="$lib" outputs/weight-projections/wave-reduce/hip-library.zstpatch -o "$lab/candidate.so"
echo "aef66ce798432068e391cc02d447caa8bbce7ee8ae44f01357520ed654a2657a  $lab/candidate.so" | sha256sum -c -
install -m 755 "$lab/candidate.so" "$lib"
GGML_RDNA3_WAVE_REDUCE=7 "$pkg/fast-128" --ctx-size 131072
```

Set `GGML_RDNA3_WAVE_REDUCE` to 0 for the control, or add 1 for IQ4_XS, 2 for multi-row weights, and 4 for split SwiGLU. The experimental binary defaults to 0. The [paired server harness](paired.py) takes the launcher, state directory, shared lock file, and output directory. It uses the same backend and saved prompt for both settings. The [projection screen](../screen.py) accepts `--mode-env GGML_RDNA3_WAVE_REDUCE --modes 0 7 7 0`. Use the candidate runtime as both libraries and set `GGML_RDNA3_DECODE=1 GGML_RDNA3_REUSE=3 GGML_RDNA3_SWIGLU=4`. The [FFN screen](ffn.py) uses the [real-weight FFN benchmark](../../ffn-swiglu/bench.cpp).

The split-wave FFN also passed a real-model check across eight graph shapes, two widths and two activation seeds. Every output batch matched byte for byte, including the reversed, distinct-input and exposed-output graphs. The three eligible shared-input IQ4_XS shapes averaged 163.04 µs in the control and 163.21 µs with the new five-column reduction. [Per-shape timings and output hashes](ffn-runs.json.gz) · [Separate experiment on integer dot-product dependencies](../../iq4-columns/dot-chains/README.md)
