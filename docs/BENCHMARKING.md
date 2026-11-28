# Benchmarking & verification methodology

How the numbers in this repo were produced, so you can compare your own card fairly.

## Principles

1. **Greedy decoding only** (`temperature 0`, `top_k 1`) so outputs are comparable bit for bit.
2. **Fixed `--n-predict` (384)** and fixed prompts; report draft acceptance (`draft_n_accepted / draft_n`).
   Speculative decoding speed depends heavily on acceptance — an "exact copy" prompt accepts ~100 % and measures
   the ceiling; a coding prompt (≈ 60 % acceptance) is the realistic number.
3. **Decode tok/s = server-reported `predicted_per_second`** (excludes the first token).
4. **Same binary, flags toggled by env** for A/B, or counter-balanced `A B B A` sessions to cancel thermal and
   clock drift. Run-to-run noise is ≈ 1–2 %; treat smaller gains as noise.
5. **Hash the output.** Every comparison records `sha256(generated_text)[:16]`. Equal hashes ⇒ identical tokens.
6. Record peak VRAM (`rocm-smi --showmeminfo vram`) — 128K sits within 1 GiB of the 20 GiB limit.

## Workloads

| Name | Context | `-ub` | Prompt |
|---|---|---:|---|
| 10K coding / copy | ≈ 10 K tokens | 512 (`-c 65536`) | code excerpt + task / "repeat the text" |
| 64K coding / copy / tail | 54–64 K tokens | 512 | same, plus a follow-up with ≈ 500 new tokens ("tail") |
| 128K coding / copy | 123,324 tokens | 256 (`-c 131072`) | same; exact-copy output SHA `3db62528ba860836` on all engines |

The corpus is the CUDA/HIP sources of the patched llama.cpp tree, truncated to the target token count
(`profile_64k_128k.py::build_corpus_text`). Exact prompts differ between machines; compare *ratios* between builds
on your own prompts, not absolute tok/s with this README.

## Reproduce with the included scripts

```bash
# 1. stock baseline: launch an UNPATCHED llama-server with the same arguments (see below), then
python3 scripts/quick-bench.py

# 2. patched, strict exact
EXACT=1 MODEL=... DRAFT=... scripts/run-server.sh 64k
python3 scripts/quick-bench.py

# 3. patched, fast
MODEL=... DRAFT=... scripts/run-server.sh 64k
python3 scripts/quick-bench.py
```

For a truly stock baseline launch the unpatched `llama-server` (or the patched one with no `GGML_RDNA3_*` and no
`LLAMA_SHARE_RS_SLOTS` in the environment) with the same arguments listed in `scripts/run-server.sh`.

The full harnesses used for the wave write-ups live next to their results, e.g.
[`bench_wave9.py`](../outputs/wave9-wide-draft/bench_wave9.py),
[`bench_wave8b.py`](../outputs/wave8b-fusions/bench_wave8b.py),
[`verify_wave8b.py`](../outputs/wave8b-fusions/verify_wave8b.py) (128-token logprob comparison) and
[`outputs/answer-quality`](../outputs/answer-quality/README.md) (290 coding cases, 189 held-out, 8 thinking tasks).
They hard-code the author's model paths and build directory.

## Fidelity checklist for a new kernel

- [ ] Isolated microbenchmark vs. the previous kernel: max |Δ| (0 for "exact" kernels), µs, GB/s.
- [ ] `0` bytes of private-segment (scratch) per kernel; VGPR count recorded.
- [ ] 128-token logprob comparison: `max|Δlogprob| = 0.000000` for exact flags.
- [ ] 384-token greedy SHA identical at 10K / 64K / 128K, coding **and** copy.
- [ ] Peak VRAM at 128K < 20 GiB.
- [ ] Draft acceptance counts equal (for exact flags).

## Profiling

Kernel-level GPU time was captured with a small `LD_PRELOAD` HIP-event shim
([`outputs/gpu-profile/events.cpp`](../outputs/gpu-profile/events.cpp)) that records start/stop events around every
kernel launch with HIP Graphs disabled (`GGML_CUDA_DISABLE_GRAPHS=1`) and a gate file to capture only a steady-state
window; [`summarize.py`](../outputs/gpu-profile/summarize.py) / [`cycles.py`](../outputs/gpu-profile/cycles.py)
bucket launches into kernel families and per-cycle time. `rocprofv3` also works but perturbs fused kernels more.
