# Qwen3.8-27B DFlash2 in vLLM on one RX 7900 XT

This experiment uses the local UD-IQ4_XS target, Q4_K_M DFlash2 draft, four proposed tokens, and the 253 W profile. The vLLM ROCm image was built at `c2cc003c5b644095cabcd5212d2967546ce344f8`. The GGUF plugin source is `497542d12327a67f806345438238ea702cadd824`.

The target registers 16 ROCM_OCTAVE full-attention layers with `octave_k3v4` and 48 GDN layers. The draft registers five sliding-window TRITON_ATTN layers with its own automatic cache dtype. The host tested all 81 draft tensors against the input GGUF. The packed version copies all 46 quantized model matrices and both Q4_K selector codebooks byte for byte. The hidden selector projection is expanded for the existing dense linear. Both vocabulary tables are shared with the target. [Weight mapping](draft-mapping.json)

The wave32 HIP kernel uses one wave per predecessor/successor pair, reads Q4_K rows in place and accumulates the edge score in FP32. On the four-token operator in two seeds, the baseline took 64.5–65.0 µs and the new kernel took 36.4–36.7 µs per eager call. All tested row argmaxes matched the reference. These measurements include eager dispatch overhead. [Samples and numeric errors](selector-results.json) · [Kernel](selector.hip)

The stock control is the user's installed Vulkan `llm-server fast-128` with four draft tokens. Each window started a fresh process and processed 63,200 or 128,000 uncached input tokens. [Raw direct and held-out controls](stock-controls.json.gz)
