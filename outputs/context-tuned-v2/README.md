# Combined decode kernel candidate for the RX 7900 XT

This candidate adds the weighted RMSNorm and fused state-space gate to the released context-tuned HIP build. It uses a 512-token microbatch for the 64K window and 256 for the 128K window. On fresh 63,200- and 128,000-token projects, it processed 720.6 and 555.1 input tok/s and generated the four coding answers at 83.92 and 72.72 tok/s. All 13 direct answers matched the released build at each window. The code passed all 290 checks, the three copies were exact, and direct structured scores were 1/8 and 2/8 with thinking disabled. Thinking-enabled structured answers scored 8/8, and held-out coding scored 189/189, at each window. Both sets of generated answers matched the earlier release. [Fresh answers and timings](qualification.json.gz) · [Input speed by prompt position](prompt-depth/README.md) · [Released build and completed quality suite](../context-tuned/README.md) · [GPU contributions for both windows](../gpu-profile/cycles/README.md)

The archive contains the server, HIP libraries, original license, launcher, cumulative source patch and SHA-256 manifest. It uses the benchmark workstation’s locally installed fast-128 model profile, ROCm and jemalloc. [Experimental runtime archive](../rdna3-context-tuned-v2.tar.zst) · [Archive checksum](../rdna3-context-tuned-v2.sha256) · [Cumulative patch](llama-gfx1100.patch)

```sh
(cd outputs && sha256sum -c rdna3-context-tuned-v2.sha256)
mkdir -p /tmp/rdna-context-v2
tar --zstd -xf outputs/rdna3-context-tuned-v2.tar.zst -C /tmp/rdna-context-v2
/tmp/rdna-context-v2/rdna3-context-tuned-v2/fast-128 --ctx-size 131072
```

Use `65536` for the smaller window. Build the patch against llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` with the [gfx1100 CMake configuration](../rdna3-decode-v2/README.md#reproduction).
