# Wave32 reductions for RX 7900 XT weight projections

This experimental HIP backend changes the final sum across the 32 lanes of a wave. It exchanges registers across the two 16-lane rows with `v_permlanex16_b32`, then exchanges values inside each row using DPP `row_xmask`. The FP32 additions retain their original order. The backend offers separate switches for the IQ4_XS matrix–vector kernel, the multi-row quantized matrix–vector kernels, and the split-wave IQ4_XS SwiGLU kernel. [Source patch against context-tuned v2](wave-reduce.patch)

In a four-process control/candidate/candidate/control screen on a Radeon RX 7900 XT, all 74 target and draft model/column/shape combinations produced byte-identical outputs in every process. Each process took the median of 89 synchronized ggml measurements per matrix after 16 warmups. For the 248,320-row Q5_K output matrix, the five-column operator averaged 1.683 ms in the two controls and 1.675 ms with native reductions. The four-column operator clocked 1.440 ms and 1.444 ms respectively. The screen includes unchanged fallback kernels. [Timings by shape and output hashes](projections.json.gz)


## Serving and answer quality

The fresh runs use 63,200 and 128,000 input tokens with zero cached tokens. The paired runs restore one identical prompt state per window. Each window has two independent server sessions per setting, with the same HIP binary and launcher settings. Each session grades four complete code answers, copies 512 tokens three times, and samples the top five tokens and their log probabilities at 192 positions. Generation rates pool timed steps after the first token. [Results and per-session throughput](serving.json) · [Raw paired sessions](paired-runs.json.gz) · [Fresh prompts, answers, scores and held-out tests](qualification.json.gz)

| Window | Fresh input tok/s, native | Coding tok/s, control → native | Exact-copy tok/s, control → native |
|---|---:|---:|---:|
| 64K | 721.4 | 83.78 → 83.95 (+0.20%) | 95.67 → 95.83 (+0.16%) |
| 128K | 555.1 | 73.85 → 73.68 (-0.23%) | 84.00 → 84.00 (+0.01%) |

At both windows, the fresh direct, thinking and held-out answers matched the earlier context-tuned release. The code passed 290/290 primary and 189/189 held-out cases. All three copies and the incident handoff passed. With thinking enabled, structured answers scored 8/8 at both windows. With thinking disabled they scored 1/8 at 64K and 2/8 at 128K. The four coding answers, copy hashes, and sampled top-five IDs and log probabilities matched the controls in every paired session.

## IQ4_XS alone

A separate eight-session comparison enabled only the IQ4_XS reduction, which saved about 0.05 ms per profiled cycle at both windows. 64K changed by +0.07% on coding and +0.23% on copying. 128K changed by +0.12% on coding and +0.20% on copying. Every coding answer, copy hash and sampled top-five distribution matched. With all three reductions enabled, the 64K gains were at most 0.20%, and the 128K results were mixed. Session-to-session changes exceeded these differences. We kept the release configuration as the serving default. [IQ4-only session rates](iq4-only.json) · [Generated answers and timings](iq4-only-runs.json.gz)

## GPU time by kernel family

Each entry is the mean milliseconds per complete speculative decode cycle for the 512-token copy. The profiler recorded 16,384 launches per trace with HIP graphs disabled. Its five complete cycles had identical launch order and dimensions in both modes after normalizing the symbol names. Normal serving throughput above was measured with profiling disabled. [Per-cycle times and counts](cycles.json) · [Trace comparison script](trace.py)

| Kernel family | Calls/cycle | 64K control → native, ms | 128K control → native, ms |
|---|---:|---:|---:|
| IQ4_XS projection | 171 | 9.311 → 9.264 | 9.355 → 9.301 |
| Multi-row projection | 148 | 14.100 → 14.167 | 14.339 → 14.163 |
| Split-wave SwiGLU | 31 | 5.165 → 5.193 | 5.209 → 5.226 |
| Other kernels | 2,203 | 28.823 → 28.811 | 35.798 → 35.350 |
| All | 2,553 | 57.399 → 57.436 | 64.701 → 64.041 |

Raw HIP event captures are available for [64K control](64-mode-0-events.txt.gz), [64K native](64-mode-7-events.txt.gz), [128K control](128-mode-0-events.txt.gz), and [128K native](128-mode-7-events.txt.gz).

## Speculative decoding

Both sides use the Qwen3.8-27B-DFlash2 Q4_K_M draft with llama.cpp `--spec-type draft-dflash --spec-draft-n-max 4`. The target verifies the draft. The generation rates count delivered tokens and include drafting and verification. The input rate measures the fresh prompt separately. 64K accepted 933/1,128 (82.7%) proposed tokens on coding and 1,224/1,224 (100.0%) on copying. 128K accepted 840/1,016 (82.7%) proposed tokens on coding and 1,224/1,224 (100.0%) on copying. [Draft-width experiment](../../draft-width/README.md)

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
