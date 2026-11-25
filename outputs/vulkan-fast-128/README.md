# Vulkan Flash Attention on the RX 7900 XT

For a fresh 131,040-token request, the packaged 256-microbatch kernel averaged **248.6 seconds to the first visible token**, compared with **436.8 seconds** across the stock controls. That saves **188.2 seconds** at the existing `fast-128` settings. The target weights, Q5_0 keys, Q4_0 values and four-token DFlash configuration matched across these runs.

Keep the prototype opt-in for now. Both engines passed all 290 hidden code checks with a 1,600-token allowance. On a reasoning question about midnight handoffs, stock answered correctly and the prototype used all 2,048 tokens without returning a visible answer.

## Running the prototype

From this directory, run `./fast-128`. It uses your restored launcher, with the packaged Vulkan library active for that process. Use `llm-server fast-128` for stock. The wrapper checks the installed backend binaries it was built against. Extra server options work after the command. Use `./fast-128 --dry-run` to inspect the model and server flags.

## Fresh-prompt speed

| Run, in execution order | Input tok/s | First visible token (s) | Complete response (s) | Peak total VRAM (GiB) |
|---|---:|---:|---:|---:|
| Stock control A | 300.5 | 436.2 | 436.8 | 18.21 |
| First tuned tile | 505.4 | 259.4 | 260.0 | 18.32 |
| Packed pairs, first build | 528.1 | 248.3 | 248.7 | 18.28 |
| 512 microbatch, first build | 530.1 | 247.3 | 247.9 | 18.88 |
| Final kernel, 256 microbatch | 528.9 | 247.8 | 248.3 | 18.31 |
| Stock control B | 299.6 | 437.4 | 438.0 | 18.09 |
| Final kernel, 256 repeat | 525.6 | 249.4 | 249.9 | 18.26 |

Each trial started a new server, warmed it with a short unrelated request, then processed the same project with prompt caching disabled for the measured request. The server reported zero cached tokens on every full read. The project placed three registry markers at its beginning, middle and end. Every completed run returned the same three values. Latencies start at the HTTP request and exclude model loading. VRAM sampling includes the desktop. The 22-token retrieval answer gives limited evidence about sustained generation speed.

The chart computes local rates from elapsed time in consecutive 16K-token intervals. Across the last interval, the final kernel averaged about **391 tokens/s** and stock about **189 tokens/s**. The 512-microbatch trial used 0.60 GiB more peak VRAM than the first 256 build and saved 0.96 seconds on that comparison. Both final verification runs used 256.

![Elapsed prefill and local input rate by input position](prefill.png)

## 64K context comparison

Both profiles ran with an explicitly verified 65,536-token server window. One fresh 65,504-token request per backend measured prefill and time from request submission to the first visible token. A second 63,200-token project left room for sustained answers and hidden tests. Each backend processed both projects from scratch with zero cached tokens. All follow-up rates exclude prompt processing.

| Workload | Stock | Prototype |
|---|---:|---:|
| Fresh input tokens/s | 441.4 | 640.0 |
| Second fresh project, 63,200 input tokens, tokens/s | 448.5 | 644.2 |
| First visible token on 65,504-token request, seconds | 148.4 | 102.4 |
| Peak total VRAM on fresh read, GiB | 16.81 | 16.97 |
| Copying code, output tokens/s (3 × 512) | 71.07 | 71.07 |
| Writing four functions, output tokens/s | 59.89 | 61.85 |
| Thinking-enabled output tokens/s, including reasoning | 52.11 | 52.58 |
| Hidden code cases passed out of 290 | 290 | 286 |
| Thinking-enabled answers correct out of 2 | 2 | 1 |

The transcription prompt contained 64,374 tokens. All six completions were byte-identical. Both fresh reads returned the correct beginning, middle and end markers. [64K timings, generated answers and scores](64k-results.json)

Stock passed all four coding tasks. The prototype’s reader implementation normalized minutes modulo 1,440, then checked for values between 1,380 and 1,500. This missed the interval from midnight through 00:59 and failed four hidden cases.

- Cross-file invoices — Stock correct (1,157 completion tokens), Prototype token limit reached without a visible answer (2,048 completion tokens).
- Midnight handoffs — Stock correct (1,172 completion tokens), Prototype correct (1,250 completion tokens).

From the package directory, use `./fast-128 --ctx-size 65536` for the Vulkan prototype or `llm-server fast-128 --ctx-size 65536` for stock. To reproduce the measurements, use `python3 bench/cold.py stock64 --out runs --ctx-size 65536` and `python3 bench/run.py stock64-quality --out runs --ctx-size 65536 --prefix-tokens 63200 --transcription-repeats 3 --code-only --code-tokens 1600 --reasoning-checks`. Supply `--launcher ./fast-128` and new result names for the prototype. Score each transcript with `python3 bench/score.py runs/NAME.json`.

## Answer generation near 128K

Rates use llama-server’s generation timing. The first output token of each answer comes from prefill and is excluded from decode throughput. Each backend used the same four-token DFlash2 setting.

| Answer workload | Stock output tok/s | Prototype output tok/s |
|---|---:|---:|
| Four coding answers | 44.79 | 45.15 |
| Two thinking-enabled answers, including reasoning tokens | 36.79 | 38.11 |
| 512-token transcription, three runs per backend | 51.18 | 51.22 |

The transcription started from the same 129,174-token prompt each time after each backend processed a fresh 128,000-token project. All six answers were byte-identical. The four coding answers passed 290 hidden cases per backend. The thinking-enabled answers followed different reasoning paths, and one prototype answer exhausted its token allowance. The new attention path handles batches of at least 128 query rows. Ordinary decode uses the existing path. [Per-request generation timings](generation-results.json)

## Quality on separate inputs

Each backend read a second **128,000-token** project from scratch and then received 13 identical questions. Facts appeared in five regions of the project. Every question received the same fixed assistant history and used greedy decoding with thinking disabled. Follow-ups reused each backend's own in-memory prefix. Four generated Python functions ran against **290** boundary and seeded test inputs hidden from the model. JSON answers were compared by value. The handoff task asked for a short, factually grounded incident summary.

| Test | Stock | Final kernel, 256 |
|---|---:|---:|
| effective configuration | Fail | Fail |
| cross-file invoices | Fail | Fail |
| retry boundary reasoning | Fail | Fail |
| midnight handoffs | Fail | Fail |
| pager lookup | Fail | Fail |
| missing information | Pass | Pass |
| archive conflict | Fail | Fail |
| incident timeline | Fail | Fail |
| incident handoff | Pass | Pass |
| billing implementation | 0/154 | 154/154 |
| retry implementation | 24/24 | 24/24 |
| reader implementation | 52/56 | 56/56 |
| pager implementation | 56/56 | 56/56 |

Stock passed 4/13 tasks. The final 256-microbatch kernel passed 6/13 tasks and 290/290 hidden function cases. Greedy answer text matched stock exactly on 7/13 tasks.

Stock hit the 600-token cap in the middle of a function. Both engines therefore repeated all four code prompts with a 1,600-token allowance. Each used a new process, rebuilt the same 128,000-token prefix, and received the same question texts and hidden tests. The code-only follow-up put the four functions first, which also changes the cache history across rounds. Stock and prototype followed identical sequences within each round.

| Function | Stock, 1,600 tokens | Final kernel, 1,600 tokens |
|---|---:|---:|
| billing implementation | 154/154 | 154/154 |
| retry implementation | 24/24 | 24/24 |
| reader implementation | 56/56 | 56/56 |
| pager implementation | 56/56 | 56/56 |

Two further questions retested arithmetic and midnight boundaries with thinking enabled and a 2,048-token allowance. These diagnostics were chosen after observing stock’s initial mistakes. Both backends received the original question wording.

| Thinking-enabled diagnostic | Stock | Final kernel |
|---|---:|---:|
| cross-file invoices | Pass | Pass |
| midnight handoffs | Pass | Fail |

Both incident handoffs correctly identified the settler worker, duplicate ledger entries, the persisted request-tag check and the unknown financial impact. Three strict JSON failures on each backend preserved the right facts in the wrong output shape. These were the effective configuration, historical-versus-current release values and 48-minute incident duration. Both correctly returned JSON null for the undocumented financial impact.

The invoice calculations show a substantive difference. The reference answers were `[0, 21, 41, 24, 0]`. Stock returned `[0, 0, 36, 24, 0]` and the final kernel returned `[3, 12, 41, 24, 0]`. The prototype recovered the capped third charge and lost the zero first charge. Both missed the second charge. Both also made direct-answer errors on a retry cap, midnight reader windows and a pager handoff. Their generated, executable functions and their direct arithmetic answers are separate quality measurements.

A secondary field-by-field review gives both backends **27/35** correct JSON values when equivalent named fields are accepted. This review was added after stock returned JSON objects for several questions. The strict task scores above use the original grader.

With 1,600 tokens available for each code answer, stock and the packaged kernel both passed **all four functions and all 290 hidden cases**. On the original 600-token exam, stock’s reader function failed four of 56 midnight-boundary inputs, and the truncated billing function could not execute. The prototype completed both functions in that first exam.

**A quality regression remains at a fixed response budget.** With thinking enabled, both returned every invoice correctly. Stock also answered all eight midnight handoffs correctly in 1,210 completion tokens. The prototype exhausted all 2,048 completion tokens without returning a visible answer. Treat this as a failure for budget-limited reasoning. These measurements support keeping the patched launcher opt-in.


On the first four 4,096-token chunks of the WikiText-2 raw test set, llama.cpp compared **8,188** teacher-forced next-token positions. Using the live logits in both passes, perplexity was **5.85827** for stock and **5.85240** for the candidate, a difference of roughly 0.10%. The original stock pass also printed 5.8583. The compact saved-reference representation alone reported 5.83061, so the live stock replay supplies the like-for-like perplexity comparison. The highest-probability token matched on **98.339%** of positions. Mean KL divergence was **0.007210**. Divergence reached **0.658** at the 99.9th percentile and **15.006** at the most divergent position. A stock replay matched its own saved top token on **100.000%**, which provides a reference for this measurement. This check scores the target model directly and uses llama.cpp’s compact reference-logit format. Its context length and corpus differ from the long-project behavior suite. [llama.cpp perplexity method](https://github.com/ggml-org/llama.cpp/blob/e6d624b9a4b95c6b52f5ca384d70b75581f9821a/tools/perplexity/README.md)

The quality tests used one synthetic project, four WikiText chunks and a single greedy seed. They leave other subjects, stochastic sampling and concurrent sessions untested. The full generated answers, individual failures and scoring details are in [quality-results.json](quality-results.json).

## What the kernel changes

Sixteen 32-lane subgroups share one 256-query by 16-key tile. The shader expands Q5 and Q4 pairs into half precision in shared memory, keeps FP32 attention accumulation, and reuses the expanded tile across the query rows. The host requests up to 24 KV partitions to keep more workgroups active. The final dispatch uses the existing kernels for caches under 1,024 positions, query batches smaller than 128 and ineligible shapes. A 64-query, 512-position check exposed a short-input regression in the first build and motivated the fallback.

| KV positions, 256 query tokens | Stock attention (ms) | Final attention (ms) | Operator speedup |
|---|---:|---:|---:|
| 16,384 | 8.86 | 4.45 | 1.99× |
| 65,536 | 37.42 | 9.93 | 3.77× |
| 130,560 | 68.47 | 19.50 | 3.51× |

Each operator time is the median of seven synchronized executions after warm-up. The numerical suite covered 16 shapes and masks, including tail batches, unaligned KV lengths and per-head masks with sinks and logit soft-capping. Maximum normalized mean squared error versus stock Vulkan was **5e-06**. The smaller CPU-reference checks reached **9.7e-05**. llama.cpp uses **5e-4** for this operator.

The tile search covered 105 distinct tile, wave, split and dispatch recipes, followed by direct comparisons of packed-pair unpacking and a shared-memory variant. Expanding K/V to an FP16 scratch buffer before attention reached about 25 ms near full context in the strongest direct-load screen and needed additional scratch memory. Reusing one shared array for K and V increased synchronization and lost to separate staging. Dispatch reordering gave little improvement on the first full-model finalist. A final alternative used stock-style softmax rescaling and rounded probabilities in the normalization sum. At 130,560 KV positions, it reduced operator error versus stock by 0.37% relative and increased median time from 19.10 to 20.59 ms across the two trials. The packaged binary uses the faster version. [Complete measurements](measurements.json)

## Reproduction

Hardware was an RX 7900 XT with Mesa RADV 26.2.6, a Ryzen 7 5700X and 32 GB host RAM. The desktop power profile was power-saver. The server used Qwen3.8-27B UD-IQ4_XS and the Q4_K_M DFlash2 model, one slot, 131,072 context and logical batch 512. The Vulkan backend was the only library exchanged during serving. Both stock controls (436.2 and 437.4 seconds) used the installed b12623. The candidate was built from `e6d624b9a4b95c6b52f5ca384d70b75581f9821a` in Release mode with GCC 16.2.1. A second build reproduced the shipped library byte for byte. Its SHA-256 is `e9312bc751a97ba894a128f7ff4f17fb8d471f3b46b9cea204daa0a01cd6b900`.

From the package directory, reproduce a speed pair or the behavioral exam with the following commands. The synthetic datasets and tests are generated locally.

```sh
python bench/cold.py stock --out /tmp/fast128-run
python bench/cold.py candidate --out /tmp/fast128-run --launcher ./fast-128
python bench/run.py quality-stock --out /tmp/fast128-quality
python bench/run.py quality-candidate --out /tmp/fast128-quality --launcher ./fast-128
python bench/score.py /tmp/fast128-quality/quality-candidate.json
python bench/run.py extended-candidate --out /tmp/fast128-quality --launcher ./fast-128 --code-only --code-tokens 1600 --reasoning-checks
```

The code grader uses Linux Bubblewrap and the system Python. To rebuild the library independently from this directory, create a new checkout and build the Vulkan target.

```sh
package_dir="$PWD"
build_dir=$(mktemp -d)
git -C /home/marco/Projects/llama.cpp worktree add --detach "$build_dir/src" e6d624b9a4b95c6b52f5ca384d70b75581f9821a
git -C "$build_dir/src" apply "$package_dir/rx7900xt-flash-attention.patch"
cmake -S "$build_dir/src" -B "$build_dir/build" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON
cmake --build "$build_dir/build" --target ggml-vulkan llama-perplexity -j8
```

The rebuilt library is in `$build_dir/build/bin`. To time the isolated attention operation under both libraries, keep the generated input shape and seed fixed.

```sh
engine_bin=/home/marco/Projects/llama.cpp/build-vulkan-current/bin
c++ -O2 -std=c++17 bench/attention.cpp -I"$build_dir/src/ggml/include" -L"$engine_bin" -Wl,-rpath,"$engine_bin" -lggml-vulkan -lggml-cpu -lggml-base -o "$build_dir/attention"
"$build_dir/attention" gpu 130560 256 7 "$build_dir/stock-output.f32"
LD_LIBRARY_PATH="$package_dir/lib" "$build_dir/attention" gpu 130560 256 7 "$build_dir/kernel-output.f32"
```

To repeat the likelihood comparison, use the pinned checkout’s `scripts/get-wikitext-2.sh` in a scratch directory and `python bench/ppl.py --help`. The scorer takes the corpus path, stock library directory and candidate library directory explicitly. [Inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill)
