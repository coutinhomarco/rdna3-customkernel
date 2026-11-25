# Qwen state-space gate on RDNA3

During generation the qwen35 graph formed each gate by adding a per-head bias, applying softplus and multiplying by a per-head weight. In the integrated HIP trace this sequence took 7.49 ms across 299 instances at 64K and 7.43 ms across 298 instances at 128K. Each sample covered 16,384 kernel launches. [Reference GPU traces](../gpu-profile/context-tuned/README.md)

The prototype fuses the three operations into one HIP launch for 48 heads and four or five token columns. It uses the backend’s existing softplus implementation and checks the intermediate nodes have no additional users or externally requested outputs. Inputs may be dense or row-strided. Its fallback preserves unsupported shapes and unsafe overlaps. Mode 1 assigns one workgroup to the entire tensor. Mode 2 assigns a 64-thread workgroup to each token. [Patch for the integrated build](softplus-gate.patch)

## Operator screen

Cells give the synchronized operator median and the summed per-operation HIP event median in microseconds. Row strides are measured in floats. GPU event sampling and normal graph timing used separate processes.

| Mode | Work assignment | 4 tokens, stride 48 | 4 tokens, stride 96 | 5 tokens, stride 48 | 5 tokens, stride 96 |
|---:|---|---:|---:|---:|---:|
| 0 | Control | 47.09 / 42.64 | 32.09 / 29.40 | 36.83 / 29.38 | 31.70 / 29.02 |
| 1 | One workgroup for the tensor | 33.51 / 17.42 | 25.57 / 10.34 | 31.97 / 15.76 | 25.14 / 10.04 |
| 2 | One workgroup per token | 33.34 / 17.28 | 25.23 / 10.36 | 32.42 / 15.42 | 24.52 / 9.96 |

All output buffers matched the control across two seeds, including inputs immediately above and below the softplus threshold, signed zero, and large positive and negative values. The screen included 32 heads, six tokens and an externally exposed addition as fallback cases. Each process warmed each graph 22 times and recorded 101 iterations per shape. The observed kernel symbols verify dispatch and fallback. [Hashes and per-process results](operator-runs.json) · [Selected mode](operator-summary.json)

The per-token workgroup had the lowest geometric mean synchronized graph time across the four supported shapes. Its gfx1100 code object uses the same softplus threshold and math path as the original unary operation. [Disassembly of the selected kernel](gfx1100-per-token.asm)

## Reproduce

Apply the [integrated patch](../context-tuned/llama-gfx1100.patch) and this directory’s patch to llama.cpp `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`, and build for gfx1100 with the [HIP configuration](../rdna3-decode-v2/README.md#reproduction). From this directory use the checkout and runtime paths below.

```sh
g++ -O3 -std=c++17 bench.cpp -I"$LLAMA/ggml/include" -L"$HIP_LIBDIR" -Wl,-rpath,"$HIP_LIBDIR" \
  -lggml-hip -lggml-base -o /tmp/softplus-bench
g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include observe.cpp \
  -L/opt/rocm/lib -lamdhip64 -ldl -o /tmp/softplus-observe.so
python3 screen.py --bench /tmp/softplus-bench --observer /tmp/softplus-observe.so --runtime "$HIP_LIBDIR" --out /tmp/softplus-results
```


## Server generation

Each window ran two control and two candidate sessions using the same HIP binary and a shared long-prompt state. The order was control, candidate, candidate, control at 64K and reversed at 128K. Each session generated three 512-token copies, four complete coding answers and four 48-position probability samples. Rates pool generated steps after the first token over server decode time. The exact-session count requires all four code answers to match the integrated release and every sampled top-five token distribution to match the control. [Per-session throughput](serving-summary.json) · [Generated answers, log probabilities and individual timings](serving-runs.json.gz)

| Window | Exact-copy tok/s, control → candidate | Coding tok/s, control → candidate | Exact sessions |
|---|---:|---:|---:|
| 64K | 94.78 → 95.65 | 83.13 → 83.54 | 4/4 |
| 128K | 82.57 → 82.92 | 72.38 → 72.68 | 4/4 |

Separate HIP event traces sampled 16,384 launches per configuration with graphs disabled. One observation covers all launches implementing the target operation. Means divide by the observed operation count for that configuration. [GPU timings](serving-profile.json)

| Window | Control / candidate observations | Mean GPU time per operation, µs |
|---|---:|---:|
| 64K | 299 / 312 | 24.76 → 8.42 |
| 128K | 298 / 312 | 24.76 → 8.44 |
