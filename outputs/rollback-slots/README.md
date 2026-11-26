# Reusing speculative rollback indices across recurrent layers

When llama.cpp verifies a DFlash2 proposal, each recurrent convolution layer stores enough state to roll back rejected tokens. All 48 layers on this RX 7900 XT constructed the same short table of slot indices in reverse order. Each construction dispatched three GPU kernels to generate, reverse and cast the indices. The patch constructs the table once per graph and reuses it while the table length and backing state buffer match. Each layer still selects its own slice of the table for the number of new tokens it received. The stored state format is identical. [Source patch](shared-slots.patch)

## GPU time at 128K

Each trace covers five complete speculative cycles from an exact-copy request with a four-token DFlash2 draft. HIP event timing used graph replay disabled. Rates during ordinary graph replay are measured separately below.

| Mean per complete cycle | Previous build | Shared indices |
|---|---:|---:|
| All GPU launches | 2,553 | 2,412 |
| Launches that construct the slot indices | 144 | 3 |
| GPU time constructing indices | 1.068 ms | 0.023 ms |
| GPU time across all recorded kernels | 61.969 ms | 61.079 ms |

The event collector recorded 16,384 launches in each trace. The table uses only the cycles bounded by consecutive draft-selection kernels and checked for a repeating sequence of dispatches. [Per-cycle times](profile.json) · [Control events](128-0-events.txt.gz) · [Shared-index events](128-1-events.txt.gz) · [Cycle boundaries](../gpu-profile/cycles.py)

Quantized weight matrix-vector products still account for 26.99 ms (44.2%) of the shared-index cycle. Native attention takes 11.79 ms (19.3%), fused gate/up projections and SwiGLU take 5.17 ms (8.5%), and Q8 activation quantization takes 3.82 ms (6.3%). These percentages describe the profiled 128K five-token verification workload. [All GPU contributions](gpu-contributions.json)

## Answer generation

Each window ran two sessions per mode with ordinary graph replay and the same restored prompt state. The rates pool timed generation steps after the first token. Both shared-index sessions beat both controls for each workload at each window. [All eight sessions](serving-runs.json.gz) · [Per-session and pooled rates](serving-summary.json)

| Window | Coding, control → shared | Exact copy, control → shared |
|---|---:|---:|
| 64K | 86.69 → 87.21 tok/s (+0.60%) | 98.70 → 99.61 tok/s (+0.92%) |
| 128K | 76.05 → 76.71 tok/s (+0.86%) | 86.66 → 87.26 tok/s (+0.70%) |

Every session reproduced the four coding answers and 290/290 test verdicts from the previously shipped attention and convolution build. All three 512-token copy hashes matched. The top-five token IDs and log probabilities matched at all 192 sampled positions in every session. [Previous reference runs](../conv-concat/serving-runs.json.gz)

## Fresh prompt processing

Both modes started a new server and processed the full prompt with zero cached tokens. Each window has one cold prompt per mode, so these differences have fewer repeats than the decode measurements. At 64K, 63,200 input tokens ran at 765.43 tok/s with sharing off and 761.38 with it on (−0.53%). At 128K, 128,000 input tokens ran at 598.82 and 596.70 tok/s (−0.35%). Sharing is an opt-in for generation on an established context. The existing attention and convolution build remains the default recommendation for fresh long prompts. [Cold control sessions](cold-controls.json.gz) · [Fresh input comparison](prefill-summary.json)

## Quality on fresh and held-out prompts

At both windows the packaged launcher returned the same 13 direct answers as the previous release from a fresh prompt. Its own saved prompt state reproduced all four held-out answers and 189/189 held-out coding cases. All three 512-token copies matched at each window. The eight thinking-enabled structured answers matched the reference and scored 8/8 on replay of the existing thinking prefix. Direct structured answers with thinking disabled scored 1/8 at 64K and 2/8 at 128K, matching the previous release. [Answers and timings](qualification.json.gz) · [Grades](qualification-summary.json)

## Installation

From the repository root, install to a new directory. The launcher includes the previously measured prompt attention, decode and state-convolution optimizations.

```sh
python3 outputs/long-context-attention/install.py --with-shared-slots /tmp/rdna3-shared
/tmp/rdna3-shared/fast-128 --ctx-size 131072
```

Use `65536` for the 64K window. To repeat the control on the same binary, set `LLAMA_SHARE_RS_SLOTS=0`. The installer verifies the host-library delta against its base and reconstructed SHA-256 digests. To rebuild from source, apply the patch to the combined llama.cpp checkout at revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` and rebuild the `llama` target. The graph-input header changes, so compilation must include translation units that depend on it. [Package identities](package.json) · [Base build and prerequisites](../conv-concat/README.md)

## Interactive 64K coding with omp-local

On Marco's workstation the verified shared-index package is installed under `~/.local/share/rdna3-customkernel/shared-slots`. Start `llm-hip-64` in one terminal and `omp-local --thinking low` in another. The launcher sets a 65,536-token window, enables thinking, sets the Qwen template's effort to low, and gives the reasoning sampler a 2,048-token budget. The 8,192-token client output allowance leaves room for a final answer as well as reasoning. The client already targets `127.0.0.1:8080/v1`. Its existing Q4_K_XL model ID is accepted as an alias for the IQ4_XS target.

To install the same interactive launcher from this repository on that host, run the following from the repository root with a fresh destination directory.

```sh
python3 outputs/long-context-attention/install.py --with-shared-slots "$HOME/.local/share/rdna3-customkernel/shared-slots"
install -m 755 outputs/rollback-slots/llm-hip-64 "$HOME/.local/bin/llm-hip-64"
```

## Repeating the serving comparison

Supply a new output directory, the benchmark GPU lock and the directory holding the previously saved 64K and 128K direct prompt states. The trial order is control, shared, shared, control at 64K and the reverse at 128K. The same executable and libraries run in both modes.

```sh
python3 outputs/weight-projections/wave-reduce/paired.py \
  --launcher /tmp/rdna3-shared/fast-128 --mode-env LLAMA_SHARE_RS_SLOTS --mask 1 \
  --states "$STATES" --lock "$GPU_LOCK" --out "$OUT"
```

The fixture uses 63,200 input tokens at a 65,536-token window and 128,000 at a 131,072-token window. Both modes use the same XFX RX 7900 XT at 253 W, 1,275 MHz driver memory setting and a −50 mV core offset, with Q5_0 keys and Q4_0 values.
