# Packing the state-space convolution input

The target model has 10,240 convolution channels and three history values per channel. During four- and five-token speculation, llama.cpp concatenates this history with a transposed projection. The general noncontiguous kernel launches one 256-thread block per channel. The gfx1100 specialization processes 128 channels per block and launches 80 blocks. Eligibility checks cover the input shapes, types and strides. Other concatenations use the existing implementation. [Source patch](concat.patch)

Mode 1 maps consecutive output elements across lanes. Mode 2 reads one channel per lane and writes the completed rows directly. Mode 3 stages the completed rows in shared memory and assigns consecutive outputs to neighboring lanes. The standalone benchmark builds a 48-node ggml graph with distinct inputs. Every output word matched an independent CPU assembly of the row, including arbitrary 32-bit payloads and three fallback shapes. [Graph benchmark](bench.cpp) · [All runs](operator-runs.json) · [Mode selection](operator-summary.json)

| Convolution input | Standard µs per node | Flat output | Row per lane | Shared tile |
|---|---:|---:|---:|---:|
| 3 history + 4 new values | 14.16 | 7.26 | 5.81 | 5.80 |
| 3 history + 5 new values | 14.38 | 4.97 | 3.65 | 3.61 |

The numbers average the median synchronized graph wall time per node for two seeds. Each visit had seven warmups and 37 timed graph executions. Real serving interleaves these calls with model layers. The driver checks actual dispatch during an instrumented model run. [Dispatch observer](dispatch.cpp)

Apply the patch to the [long-context attention build](../long-context-attention/README.md) and rebuild the HIP backend. With `LLAMA_CPP` pointing to the checkout and `RUNTIME` to the built library directory, run these commands from this directory.

```sh
g++ -O3 -std=c++17 bench.cpp -I"$LLAMA_CPP/ggml/include" -L"$RUNTIME" \
  -Wl,-rpath,"$RUNTIME" -lggml-hip -lggml-base -o /tmp/conv-concat
python3 screen.py --bench /tmp/conv-concat --runtime "$RUNTIME" --out /tmp/conv-concat.json
```

## Measured GPU contribution

The instrumented five-query 128K copy made 48 convolution concatenations per complete speculative cycle. The five-cycle mean fell from 0.937 to 0.377 ms. Mean time for all recorded kernels fell from 62.399 to 61.796 ms. The trace used the long-context softmax in both builds. The observer confirmed that the real server dispatched the custom kernel for four and five new values. [Per-cycle measurements](profile.json) · [Actual dispatch](dispatch.txt) · [Candidate events](128-candidate-events.txt.gz) · [Control events](../long-context-attention/decode-5.txt.gz)


## Answer generation and quality

Counterbalanced sessions isolated the incremental effect of the convolution kernel on top of the long-context attention build. Each mode ran twice at each window. A session restored the same direct prompt, completed four coding tasks and made three 512-token exact copies. Every coding answer, verdict, copy hash and sampled top-five distribution at 192 positions matched the published reference. Rates pool generated steps after the first token. [Full sessions](serving-runs.json.gz) · [Per-session rates](serving-summary.json)

| Context | Coding tok/s, attention only → attention + convolution | Exact-copy tok/s, attention only → attention + convolution |
|---|---:|---:|
| 64K | 86.20 → 87.18 (+1.14%) | 98.38 → 99.35 (+0.99%) |
| 128K | 76.15 → 76.97 (+1.08%) | 86.65 → 87.59 (+1.09%) |

The following direct sessions measured the complete change from context-tuned v2 through both new kernels. All four prompts started with zero cached tokens. The XFX RX 7900 XT used the same 253 W cap, 1,275 MHz driver memory setting and −50 mV offset. [Side-by-side rates](combined-summary.json) · [Fresh outputs and held-out answers](fresh-and-heldout.json.gz) · [Control answers](../long-context-attention/direct-controls.json.gz)

| Window | Fresh input tokens | Prompt tok/s, v2 → both | Coding tok/s, v2 → both | Exact-copy tok/s, v2 → both |
|---|---:|---:|---:|---:|
| 64K | 63,200 | 743.24 → 764.39 | 86.20 → 87.17 | 98.63 → 99.92 |
| 128K | 128,000 | 571.96 → 600.86 | 75.22 → 77.02 | 86.09 → 88.06 |

At each window, all 13 direct answers matched v2, including 290/290 coding cases and the incident handoff. All three 512-token copies matched, and the held-out code passed 189/189 cases from the combined build’s own freshly saved checkpoint. Replaying the eight thinking-enabled questions on the attention build’s freshly computed thinking prefix produced identical answers and eight passes at each window. Direct structured answers with thinking disabled scored 1/8 at 64K and 2/8 at 128K, matching v2. The full replay also checked direct and held-out answers. [All replayed answers and grades](replayed-quality.json.gz)

## Run both kernels

From the repository root, install to a new directory, then select the context window.

```sh
python3 outputs/long-context-attention/install.py --with-conv-concat /tmp/rdna3-fast
/tmp/rdna3-fast/fast-128 --ctx-size 131072
```

Use `65536` for 64K. The launcher enables the convolution kernel at both windows. For the attention-only configuration, set `GGML_RDNA3_CONV_CONCAT=0`. The installer reconstructs the measured library from the tracked v2 archive and two binary deltas, checking SHA-256 after each application. [Package identity](package.json) · [Installer](../long-context-attention/install.py)
