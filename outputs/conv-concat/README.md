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
