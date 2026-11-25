# Combined decode kernel candidate for the RX 7900 XT

This candidate adds the weighted RMSNorm and fused state-space gate to the released context-tuned HIP build. It uses a 512-token microbatch for the 64K window and 256 for the 128K window. Its first fresh 63,200-token request processed input at 720.6 tok/s. The four coding completions averaged 83.92 tok/s and matched the released answers on all 290 checks. All 13 direct answers matched, including the 1/8 direct structured score with thinking disabled. The longer evaluation is in progress. [Fresh 64K answers and timings](qualification.json.gz) · [Released build and completed quality suite](../context-tuned/README.md) · [GPU contributions for both windows](../gpu-profile/cycles/README.md)

The archive contains the server, HIP libraries, original license, launcher, cumulative source patch and SHA-256 manifest. It uses the benchmark workstation’s locally installed fast-128 model profile, ROCm and jemalloc. [Experimental runtime archive](../rdna3-context-tuned-v2.tar.zst) · [Archive checksum](../rdna3-context-tuned-v2.sha256) · [Cumulative patch](llama-gfx1100.patch)

```sh
(cd outputs && sha256sum -c rdna3-context-tuned-v2.sha256)
mkdir -p /tmp/rdna-context-v2
tar --zstd -xf outputs/rdna3-context-tuned-v2.tar.zst -C /tmp/rdna-context-v2
/tmp/rdna-context-v2/rdna3-context-tuned-v2/fast-128 --ctx-size 131072
```

Use `65536` for the smaller window. Build the patch against llama.cpp revision `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` with the [gfx1100 CMake configuration](../rdna3-decode-v2/README.md#reproduction).
