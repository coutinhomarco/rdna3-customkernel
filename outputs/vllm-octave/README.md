# Qwen3.8-27B DFlash2 in vLLM on one RX 7900 XT

This experiment uses the local UD-IQ4_XS target, Q4_K_M DFlash2 draft, four proposed tokens, and the 253 W profile. The vLLM ROCm image was built at `c2cc003c5b644095cabcd5212d2967546ce344f8`. The GGUF plugin source is `497542d12327a67f806345438238ea702cadd824`.

The target registers 16 ROCM_OCTAVE full-attention layers with `octave_k3v4` and 48 GDN layers. The draft registers five sliding-window TRITON_ATTN layers with its own automatic cache dtype. The host tested all 81 draft tensors against the input GGUF. The packed version copies all 46 quantized model matrices and both Q4_K selector codebooks byte for byte. The hidden selector projection is expanded for the existing dense linear. Both vocabulary tables are shared with the target. [Weight mapping](draft-mapping.json)

The wave32 HIP kernel uses one wave per predecessor/successor pair, reads Q4_K rows in place and accumulates the edge score in FP32. On the four-token operator in two seeds, the baseline took 64.5–65.0 µs and the new kernel took 36.4–36.7 µs per eager call. All tested row argmaxes matched the reference. These measurements include eager dispatch overhead. [Samples and numeric errors](selector-results.json) · [Kernel](selector.hip)

The stock control is the user's installed Vulkan `llm-server fast-128` with four draft tokens. Each window started a fresh process and processed 63,200 or 128,000 uncached input tokens. [Raw direct and held-out controls](stock-controls.json.gz)

## Serving results

On this RX 7900 XT, use the tuned llama.cpp HIP build for single-session coding. The Q4 DFlash2 model served successfully in vLLM with four proposed tokens and Octave K3/V4 target KV. At 64K it was 2.45× slower on fresh input and 6.49× slower on coding than the original Vulkan control. This compares the two serving stacks end to end. The trial stopped before a vLLM 128K measurement or a completed thinking-enabled grade. [Measured rates and grades](measurements.json) · [vLLM answers and per-request counters](vllm-64-requests.json.gz) · [GPU telemetry](vllm-64-gpu.csv.gz)

| Window and stack | Fresh prompt tok/s | Coding tok/s | Exact copy tok/s |
|---|---:|---:|---:|
| 64K original Vulkan | 463.43 | 60.45 | 71.48 |
| 64K vLLM, eager | 189.05 | 9.31 | 10.73 |
| 128K original Vulkan | 313.11 | 45.45 | 52.51 |
| 128K vLLM | — | — | — |

Both 64K stacks returned three exact 512-token copies, passed 290/290 primary and 189/189 held-out coding cases, passed the incident handoff, and answered 1/8 direct structured questions exactly. vLLM accepted 1,236 of 1,236 proposed tokens during the copies. Fresh input timing covers 63,200 uncached input tokens. The decode figures pool generated tokens after the first over server decode seconds. The 128K control used 128,000 uncached input tokens. Each cold rate is one run.

The packed selector was measured in isolation and used by the working vLLM profile. Two subsequent kernel prototypes compiled before the halt. Their accuracy and performance are unmeasured. [Five-query Octave verification and small-batch IQ4_XS projection](prototypes/README.md)

## Reproduce on an RX 7900 XT

This setup uses two existing GGUFs from the model directory. The preparation step downloads the tokenizer, chat template and configuration files at pinned revisions and repackages the local draft on CPU. The 81-tensor header used to cross-check its names and shapes is included. Allow about 1.1 GiB for the repacked drafter, plus the container image and build scratch. The measurements use one text request at a time.

From the repository root, set `MODEL_DIR` to the absolute directory holding both GGUFs. These commands create a separate container and plugin checkout.

```sh
LAB="$PWD/work/octave-repro"
mkdir -p "$LAB/data"
git clone https://github.com/vllm-project/vllm-gguf-plugin "$LAB/plugin"
git -C "$LAB/plugin" checkout --detach 497542d12327a67f806345438238ea702cadd824
IMAGE=docker.io/vllm/vllm-openai-rocm:nightly-rocm100-c2cc003c5b644095cabcd5212d2967546ce344f8
podman run -d --name rdna3-octave --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add keep-groups --network host --shm-size 6g \
  -v "$PWD/outputs/vllm-octave:/experiment:ro" -v "$LAB/plugin:/plugin:rw" \
  -v "$LAB/data:/lab:rw" -v "$MODEL_DIR:/models:ro" --entrypoint /bin/sleep "$IMAGE" infinity
podman exec rdna3-octave /experiment/install-in-container.sh
podman exec rdna3-octave /experiment/serve.sh 64
```

With the server ready and freshly started, run the benchmark from a second terminal. Use a fresh server process and output filename for each window. The benchmark uses vLLM's per-request prefill and decode timing counters, checks draft proposal and acceptance counts, validates the copied prefix, executes hidden code cases with `bwrap`, and grades final structured answers with and without thinking.

```sh
python3 outputs/vllm-octave/bench.py 64 "$LAB/vllm-64.json"
```

The existing lab container on Marco’s machine already has the converted draft and compiled selector. The compact shard layout, block-outermost hybrid KV pool and a separate BF16 sliding draft cache make the GGUF pair fit alongside target Octave. [Pinned Octave kernel and cache-format documentation](https://github.com/vllm-project/vllm/blob/c2cc003c5b644095cabcd5212d2967546ce344f8/docs/design/rocm_octave.md)
