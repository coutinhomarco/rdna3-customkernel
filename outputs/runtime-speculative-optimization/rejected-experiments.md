# Rejected & Negative-Result Experiments

Every rejected hypothesis from the Wave 10 and Runtime/Speculative Optimization campaigns is recorded here with its exact measured numbers and root cause so future work does not repeat the same dead ends without addressing the underlying failure mechanism.

---

## 1. Static `LLAMA_DFLASH_VOCAB_TRIM=32768` (Qwen3.8-27B)
- **Measured Result**: Coding dropped `91.21 → 86.73 tok/s` (**−4.9%**), copy dropped `139.31 → 124.07 tok/s` (**−11.0%**).
- **Root Cause**: Without a frequency-sorted token shortlist, truncating raw vocab IDs at `32,768` drops common coding/prose tokens above ID 32K, reducing accepted tokens (`263/473 → 252/517` coding, `306/306 → 293/359` copy) and costing more target verifications than the draft LM head savings.
- **Status**: Rejected. `VocabTrim=98304` (`877fb7cb9`) retains 100% acceptance while still cutting draft LM head latency **2.36×** (`1,280.4 → 542.1 µs`).

## 2. `ngram-simple,draft-dflash` (`n=6, m=4`) (Qwen3.8-27B)
- **Measured Result**: Coding `91.11 tok/s` vs `91.21` baseline; copy `138.98 tok/s` vs `139.31` baseline.
- **Root Cause**: `ngram-simple` did not fire in this speculative chain on `quick-bench.py`.
- **Status**: Rejected in favor of `ngram-mod,draft-dflash` (`n-match=8, n-min=4, n-max=4`).

## 3. `--backend-sampling` (Experiment B-lite) (Qwen3.8-27B & Inkling-2-Mini)
- **Measured Result**:
  - **Qwen3.8-27B Coding**: `99.89 → 99.51 tok/s` (`d2h_async` dropped `716.06 → 167.77 MB` [−76.6%], host idle dropped `454.4 → 356.0 ms`, but GPU active time rose `3,517.25 → 3,629.41 ms` [+112.2 ms]).
  - **Inkling-2-Mini Coding**: `104.32 → 103.22 tok/s` (`d2h_async` dropped `992.10 → 505.56 MB` [−49.0%], host idle dropped `588.1 → 504.9 ms`, but GPU active time rose `3,322.35 → 3,427.21 ms` [+104.9 ms]).
  - **Inkling-2-Mini Copy**: `157.63 → 157.72 tok/s`.
- **Root Cause**: Over PCIe Gen4, asynchronous D2H logit transfers only cost ~83–98 ms across 384 tokens, whereas llama.cpp's backend sampling kernels add **+105–112 ms** of GPU compute/launch overhead.
- **Status**: Rejected (net flat / slight regression).

## 4. Piecewise HIP Graphs (Experiment F)
- **Measured Result**: Experiment A (`graph_trace.so`) showed total `hipStreamBeginCapture` + `hipStreamEndCapture` + `hipGraphInstantiate*` + `hipGraphExecUpdate` overhead is **12.9 ms (0.32% of wall)** on Qwen3.8-27B coding and **22.2 ms (0.57%)** on Inkling-2-Mini coding (**32.3 ms / 1.15%** on copy).
- **Root Cause**: HIP Graph management is already negligible in steady-state speculative decoding; the ~11%–15% host gap is `stream_sync` / CPU-side loop orchestration, not graph capture/update.
- **Status**: No-Go.

## 5. Grouped NVFP4 MoE v1 (`GGML_RDNA3_NVFP4_GROUPED=1`) (Inkling-2-Mini)
- **Measured Result**: Regressed **~4×** — coding dropped `103.90 → 26.67 tok/s` (with SHA mismatch `df69872229f6382e` vs `d856153e1e83118c`), copy dropped `156.22 → 40.80 tok/s`.
- **Root Cause**:
  1. Runtime-indexed accumulator arrays `tmp[r][m]` (`m < n_match`) forced the compiler to spill accumulators to VGPR scratch memory, destroying throughput.
  2. Logic bug in grouped slot indexing caused coding output divergence.
- **Status**: Reverted cleanly from `mmvq.cu`. Future attempts must use compile-time specialized `M=2/3/4` bucket kernels (or WMMA tiles) with zero runtime-indexed register arrays.
