# Adaptive speculative decoding on the RX 7900 XT

The optional DFlash2 setting improved 512-token exact-copy generation by **11.8% at 64K** and **10.7% at 128K** over HIP v3. Throughput on two coding suites ranged from 1.8% slower to 0.5% faster. The four-token v3 profile remains the default for general use. [Raw timings, answers and grades](model-results.json)

| Window | Engine | Exact copy tok/s | Original coding tok/s | Held-out coding tok/s | Original cases | Held-out cases | Thinking questions |
|---|---|---:|---:|---:|---:|---:|---:|
| 64K | v3 | 92.71 | 79.46 | 80.63 | 290/290 | 189/189 | 2/2 |
| 64K | Adaptive | 103.62 | 79.78 | 81.02 | 290/290 | 189/189 | 2/2 |
| 128K | v3 | 80.62 | 71.78 | 67.04 | 290/290 | 189/189 | 2/2 |
| 128K | Adaptive | 89.23 | 71.46 | 65.85 | 290/290 | 189/189 | 2/2 |

Each engine restored the same saved prefix for a window. Rates pool generated steps after the first token over server generation time. Four repetitions per engine produced the same 512 tokens on the copy task. The two coding columns each cover four programming tasks with one response per task and build. All eight coding answers matched v3 byte for byte at 64K. At 128K, two held-out answers differed in wording or implementation and passed all their cases. The thinking questions cover invoice reconciliation and midnight handoffs. [Held-out tasks and case generator](holdout.py)

The draft starts at four tokens and grows to seven after eight consecutive fully accepted rounds. A partial or rejected round resets the counter. Always using seven passed 286/290 of the original coding cases at 64K. The 64K selection screen compared thresholds of four, eight and sixteen consecutive successes and chose eight for its coding throughput. The held-out tasks and 128K window were scored after selection. [Selection measurements](selection.json) · [DFlash2 source change](adaptive-dflash2.patch)

The HIP attention kernel processes up to 48 grouped query-head rows in a single workgroup when verifying six to eight queries. This reuses loaded keys and values across all rows in the group. At 131,072 KV positions, the eight-query operator dropped from 1.622 ms to 1.375 ms. All nine tested shapes produced matching output hashes. [Operator results](attention-results.json) · [Kernel change](wide-attention.patch)

## Run on the benchmark workstation

From the repository root, extract both runtime packages. The optional launcher defaults to seven maximum draft tokens and an eight-round threshold. Use a 65,536-token context for 64K.

```sh
cd outputs
sha256sum -c rdna3-decode-v3.sha256
sha256sum -c draft-width-runtime.sha256
tar --zstd -xf rdna3-decode-v3.tar.zst
tar --zstd -xf draft-width-runtime.tar.zst
./draft-width/fast-128 --ctx-size 131072
```

For a source build, apply the complete v3 patch to llama.cpp commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`. Apply both patches in this directory, rebuild the server and set `LLAMA_DFLASH_FULL_ROUNDS=8` with `--spec-draft-n-max 7`. [Base patch and build](../rdna3-decode-v3/README.md) · [llama.cpp license](../rdna3-decode-v3/LLAMA-LICENSE)

## Repeat the quality and speed comparison

From the repository root, the following commands use a writable copy of the v3 benchmark. Use fresh output directories. Pass `--holdout` to score the four additional tasks, or `--reason` for the two thinking questions.

```sh
cp -a outputs/rdna3-decode-v3/bench /tmp/rdna-wide-bench
cp outputs/draft-width/holdout.py /tmp/rdna-wide-bench/
patch /tmp/rdna-wide-bench/compare.py < outputs/draft-width/benchmark.patch
python3 /tmp/rdna-wide-bench/compare.py /tmp/wide-64 --window 64 --repeat 4 \
  --control outputs/rdna3-decode-v3/fast-128 --candidate outputs/draft-width/fast-128
python3 /tmp/rdna-wide-bench/compare.py /tmp/wide-128-holdout --window 128 --holdout \
  --control outputs/rdna3-decode-v3/fast-128 --candidate outputs/draft-width/fast-128
```
