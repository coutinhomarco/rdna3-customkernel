# Multi-Agent Serving & Concurrent Scheduling (P2)

Use this reference **only** when optimizing concurrent multi-slot / multi-agent workloads (`-np > 1`). Single-sequence interactive serving (`-np 1`) and concurrent multi-agent serving (`-np >= 2`) are distinct optimization regimes: maximizing aggregate throughput often degrades per-agent interactive latency (ITL/TTFT).

---

## 1. Key Metrics (Never Optimize Aggregate `tok/s` Alone)

| Metric | Definition | Target Regime |
| :--- | :--- | :--- |
| **TTFT** (`P50 / P95 / P99`) | Time from request arrival to first emitted token | Cold / incremental prompt prefill + queueing wait |
| **ITL** (`P50 / P95 / P99`) | Inter-token latency per active stream | Decode step time × concurrency contention |
| **Aggregate `tok/s`** | Sum of emitted tokens across all slots / wall time | Scales with MoE weight reuse `B_eff = B·k_e/E` |
| **Task Completion Time** | End-to-end multi-turn wall time including tool waits | True agentic productivity metric |
| **Fairness / Starvation** | Max ratio of worst-slot to median-slot ITL | Prevents long prefills from starving decode slots |

---

## 2. Core Multi-Agent Knobs & Trade-Offs

1. **Shared-Prefix KV Caching (`--cache-prompt`, `--ctx-checkpoints`):**
   - Multiple agents sharing a system prompt or codebase snapshot pay cold prefill **once** and reuse prefix KV blocks, cutting both TTFT and VRAM pressure.
2. **Prefill/Decode Interference & Chunked Prefill (`-ub`):**
   - Large `-ub 512` maximizes cold prefill `t/s` but injects `~150–250 ms` ITL stalls into concurrent decoding agents.
   - Under `-np >= 2` interactive serving, lowering `-ub` to `128–256` trades ~15–20% prefill speed for drastically better `P95/P99` ITL.
3. **MoE Weight Reuse Benefit Under Concurrency:**
   - At `-np 1` (`B=1`), sparse MoEs (e.g., `E=256, k=8`) read `8` experts for 1 token (`1.0×` reuse).
   - At `-np 4..8` (continuous batching), `B` increases without speculative rejection waste, raising active expert overlap (`E[U(B)]`) and shifting MatVecQ toward compute-efficient batched execution.
4. **Admission Control & Speculative Interaction:**
   - Under heavy concurrency (`B_active >= 4`), speculative decoding (`n_max=3` × 4 slots = `B=16`) often **hurts** aggregate throughput because target batch is already near the MatVecQ/MMQ ridge point; automatically reduce `n_max` or disable speculation as active slot count rises.
   - Enforce a hard VRAM cap across `np × (ctx_per_slot)` with zero GTT spill before enabling extra slots.
