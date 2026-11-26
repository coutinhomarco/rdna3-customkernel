# Query storage and gfx1100 register spills

The four-token paired value kernel with the partition mask check compiled to 256 VGPRs, nine VGPR spills and 62,464 bytes of shared memory. Modes 1, 2 and 3 carry two, four or eight query fragments split between the halves of a wave. They reconstruct duplicated operands with native cross-row exchanges immediately before WMMA. Mode 4 moves 16 extra query components to shared memory and narrows the padded probability rows. Mode 5 adds two split register fragments to mode 4. All five eliminated the compiler-reported spills. [Compiler resources](resources.json)

Mode 4 used 255 VGPRs and 65,536 bytes of shared memory. On the 123,136-key causal case it took 17.44 ms versus 17.86 ms for the control. On the 63,232-key causal case it took 17.65 versus 17.74 ms. At 131,072 keys with finite bias it took 21.43 versus 22.08 ms. Every result matched the control byte for byte. The selected serving source uses mode 4. [Operator results](operator-summary.json) · [Timings and hashes](operator-runs.json.gz)

Apply [this patch](storage.patch) after the [combined tile patch](../combined-tiles/combined.patch). Use the [operator build script](../../decode-attention/softmax/build.sh) with `query-storage` and the [prefill screen](../value-layout/screen.py) with `--explicit-causal`.
