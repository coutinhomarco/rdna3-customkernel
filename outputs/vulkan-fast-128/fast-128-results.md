# Faster 128K coding sessions on the Radeon RX 7900 XT

Keep llama.cpp and Vulkan. For a coding session you revisit, save the slot before shutdown and restore it when you return. For a fresh repository, the Vulkan operator profile below identifies where custom GPU work would pay off.

## Resume a session

The executable in this directory calls your restored `llm-server` launcher and llama.cpp’s local slot API. Start it from this directory in a terminal.

```sh
cd "/home/marco/Documents/Codex/2026-11-25/https-github-com-sybil-solutions-inference/outputs"
./fast-128-session serve --drafts 6
```

Use your normal chat client. When a turn finishes, save slot 0 from a second terminal in the same directory.

```sh
./fast-128-session save billing
```

On your next visit, start the server with the same command and wait for it to load. Restore the slot before continuing the conversation in your client.

```sh
./fast-128-session restore billing
```

The client still sends its conversation history. The server reuses the longest matching token prefix. The helper stores a named snapshot under `${XDG_CACHE_HOME:-$HOME/.cache}/llm-server/fast-128`. Saving the same name updates that snapshot. Use the same model, build, adapter and cache configuration when restoring. The measured 129,926-token snapshot occupied **2.96 GiB**. Both control and candidate took about **0.83 s** to save it on this machine.

For ordinary serving without disk snapshots, your original command is `llm-server fast-128`. To try six drafts on a single launch, use `llm-server fast-128 --spec-draft-n-max 6`.

## Fresh prompts and coding replies

The same 129,904-token synthetic project went through three fresh server processes in the order shown. The initial request retrieved three markers positioned at the beginning, middle and end. Each process then answered six different coding prompts using the cached project. Decode is the median per-request generation rate. Reply time includes the HTTP round trip.

| Setting | First read and answer | Cold input tok/s | Coding decode tok/s | Median coding reply | Peak total VRAM |
|---|---:|---:|---:|---:|---:|
| Four drafts, first control | 432.3 s | 301.1 | 46.9 | 6.01 s | 18.13 GiB |
| Six drafts | 434.9 s | 299.2 | 48.2 | 5.74 s | 18.37 GiB |
| Four drafts, second control | 433.8 s | 300.0 | 47.2 | 5.98 s | 17.98 GiB |

All three fresh runs recovered the three markers, and the generated code passed all six task checks. Six drafts raised median decode by about 2–3% over the two controls. The six prompts took **35.85 s** in total with six drafts and **36.23–36.34 s** with four. Six drafts produced 19 more output tokens and changed three of the six greedy answers compared with the first control. The earlier November 11 experiment on build b12110 also favored six drafts near 123K, with 48.33 versus 46.83 aggregate coding tok/s.

## After a server restart

Each test started a fresh server, loaded the matching local snapshot, and repeated the same retrieval and six coding prompts. Restart measurements begin with the model already loaded and the snapshot in the operating system’s file cache. The server reused **129,900** prompt tokens and evaluated **4**. All restart tests returned the three exact marker values.

| Drafts | Load snapshot | Answer | Total | Coding answers identical to same-draft cold run | Coding task checks passed |
|---|---:|---:|---:|---:|---:|
| Four | 1.64 s | 0.96 s | 2.60 s | 1/6 | 5/6 |
| Six | 1.52 s | 0.96 s | 2.48 s | 4/6 | 6/6 |
| Six, repeat | 2.32 s | 0.96 s | 3.28 s | 4/6 | 6/6 |

The four-draft restored run generated one failing test for the retry limit. Its test expected a cutoff at 10 retries, while the source allows 10 and cuts off above 10. These six coding tasks provide a small functional check. Exact regenerated code can vary even with temperature zero. A first encounter with a new prefix still requires the cold read.

## Fresh input near the end of the window

For each microbatch setting, six different additions of 906–910 new tokens followed the same restored project. Each requested the final route name. All runs used a logical batch of 512 and six draft tokens. The two 256 controls bracket the 512 candidate. The 128 screen followed them. Keep the existing 256 microbatch for this workload.

| Physical microbatch | Median new input tok/s | Median whole reply | Correct route |
|---|---:|---:|---:|
| 256, control A | 169.2 | 5.58 s | 6/6 |
| 512 | 150.7 | 6.25 s | 6/6 |
| 256, control B | 169.2 | 5.58 s | 6/6 |
| 128 | 149.9 | 6.27 s | 6/6 |

For the operator profile, a separate process enabled llama.cpp’s Vulkan timing instrumentation and ingested 907 new tokens at the same position with a microbatch of 256 and one output token. The shares below describe that extension. The uninstrumented runs above supply the performance figures.

| Vulkan operator family | Share of instrumented GPU operator time |
|---|---:|
| Flash Attention | 76.3% |
| Matrix multiplication | 21.6% |
| Gated DeltaNet | 0.5% |
| RMS_NORM_MUL RMS_NORM | 0.3% |

At this position, Flash Attention dominated. For an engine experiment, prototype one change to llama.cpp’s Vulkan Flash Attention path for Q5_0 keys, Q4_0 values and a head dimension of 256. Compare that change with the same 907-token extension and then a cold, full-size prompt. Zig would change the host implementation. A GPU kernel change addresses the operation measured here. An independent AMD implementation could also use HIP. [AMD HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/what_is_hip.html)

## Hardware and scope

The machine used a Ryzen 7 5700X, a 20 GB Radeon RX 7900 XT, Mesa RADV 26.2.6 and llama.cpp b12623 (`e6d624b9a`). The target was Qwen3.8-27B UD-IQ4_XS with a Q4_K_M DFlash2 draft model. The profile uses one 131,072-token slot, all GPU layers, Flash Attention, Q5_0 keys and Q4_0 values. Runs kept the desktop's power-saver setting and automatic GPU power management. The benchmark disabled thinking, used greedy sampling with seed 42, and capped coding output at 384 tokens. Behavioral checks used isolated Python processes, the generated tests and small reference cases. Other workloads, sampling settings and concurrency can change the results.

A 256 MiB device-to-device copy measured **615 GB/s** including reads and writes. The dense target block weights plus output projection occupy **13.44 GB**. Its 128K key/value allocation is another **2.68 GB**. A simple one-token, one-target-pass bandwidth estimate is roughly **38 tokens/s** at that position before recurrent state and overhead. Speculative verification can emit several tokens per target pass. The model's observed speculative rate therefore needs its own timed workload.

A separate rocBLAS FP16 matrix multiplication with FP32 accumulation reached **106.6 TFLOP/s** at 4096³ and **102.8 TFLOP/s** at 8192³. As a rough scale for cold input, the target’s block matrices plus causal attention average roughly 74 GFLOP per input token at this length. Assuming 50% of the larger GEMM's rate gives about 690 input tok/s. That assumption omits recurrent operations, dequantization and other runtime costs. The locally measured cold rate is about 300 input tokens/s.

The helper is opt-in. The original launcher directory, including its existing working-tree edits, was restored from Trash. The live benchmarks used port 18731 and disabled Hermes sync.

The experiment used the linked skill’s interleaved-control method. **Skill review outcome — review before running its automation.** The integration example configures a privileged memory probe and a container stop command, and the publishing guide calls for a public branch. This benchmark used a local HTTP client, per-process monitoring and local artifacts. [Inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation) · [llama.cpp slot API](https://github.com/ggml-org/llama.cpp/blob/e6d624b9a4b95c6b52f5ca384d70b75581f9821a/tools/server/README.md#post-slotsid_slotactionsave-save-the-prompt-cache-of-the-specified-slot-to-a-file)
