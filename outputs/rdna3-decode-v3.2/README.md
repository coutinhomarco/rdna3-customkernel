# Native RX 7900 XT decode runtime, v3.2

This llama.cpp build fuses eligible IQ4_XS feed-forward gate/up projections and SwiGLU, and shares packed activations for other eligible adjacent projections. The launcher selects the verified gfx1100 kernels for the target and draft using the installed fast-128 model profile. The runtime uses the original quantized weights, KV settings and 256-token prompt microbatch from that profile.

```sh
sha256sum -c SHA256SUMS
./fast-128 --ctx-size 65536
```

For 128K use `./fast-128 --ctx-size 131072`. The launcher expects Linux ROCm, gfx1100, jemalloc at `/usr/lib/libjemalloc.so.2` and the installed `~/.local/bin/llm-server` launcher with the target and draft models present. It starts a separate HIP server. Run one server at a time on the card.

The full source patch applies to llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Modes can be selected explicitly with `GGML_RDNA3_SWIGLU` and `GGML_RDNA3_REUSE`. The defaults are 4 and 3, respectively. Set both to 0 to select the v3.1 decode paths in this build. [Kernel, matched serving measurements and generated answers](https://github.com/coutinhomarco/rdna3-customkernel/tree/main/outputs/ffn-swiglu) · [Build configuration](https://github.com/coutinhomarco/rdna3-customkernel/tree/main/outputs/rdna3-decode-v2#reproduction)
