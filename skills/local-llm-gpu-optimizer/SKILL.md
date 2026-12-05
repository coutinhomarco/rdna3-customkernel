---
name: local-llm-gpu-optimizer
description: >-
  Modular, hardware-aware mathematical and algorithmic framework for optimizing
  local LLM inference (llama.cpp / CUDA, HIP/ROCm, Metal, Vulkan) toward
  physical hardware limits. Covers hierarchical roofline, Red-Blue Pebble I/O
  bounds, work-span/Little's Law MLP, algebraic/graph fusion, kernel autotuning,
  speculative decoding (Dinkelbach, prefix survival, calibration), honest
  MILP/KKT/SOSC serving optimization, 6-level numerical correctness, statistical
  validation, and power/clock elasticity.
---

# Local LLM GPU Inference Optimizer v2.0

A modular, evidence-driven framework for discovering, implementing, and validating **mathematically grounded** optimizations for local LLM inference on any GPU.

> **Core Principle:** Eliminate unnecessary computation and data movement *before* accelerating existing work. Always answer five questions: (1) minimum computation required, (2) minimum data movement required, (3) minimum hardware time under active constraints, (4) measured gap vs. those limits, and (5) whether an algebraic, algorithmic, scheduling, or kernel change closes that gap without breaking required numerical guarantees.

---

## Non-Negotiable Rules

1. **Measure real populated context depth, not empty `-c` allocation.** Prefill to target depth before measuring decode, incremental prefill, or speculative acceptance.
2. **Track both Device VRAM and Host/GTT spill.** On ROCm/Linux read `/sys/class/drm/card*/device/mem_info_vram_used` and `mem_info_gtt_used`; on CUDA use `nvidia-smi`; on Metal monitor wired/swap pressure. Any silent spill invalidates a "fits in VRAM" claim.
3. **Declare explicit numerical correctness class (6-level taxonomy).** Never rely blindly on a single greedy SHA alone for sparse MoE/recurrent models where a `0.5 ULP` reduction change flips a tie-break expert; pair isolated double-precision kernel verification with end-to-end token/distribution checks (see `references/numerical-and-statistics.md`).
4. **Enforce statistical significance before claiming a win.** Run paired/interleaved A/B repetitions, record effective clocks/power/temp, and compute confidence intervals via `scripts/stats_validator.py`. Classify results as `CONFIRMED_WIN`, `LIKELY_WIN`, `INCONCLUSIVE`, or `CONFIRMED_REGRESSION`.
5. **Profile before coding and verify firing rates after coding.** Compute `%` runtime share and Amdahl ceiling before editing; after building a fusion/kernel, trace it to confirm it actually fires (`> 0` launches) before benchmarking.
6. **Separate universal laws from hardware/model constants.** Never assume RDNA3 Wave32/VGPR cliffs, CUDA Tensor Core tiles, or Qwen4/DFlash2 constants apply to other GPUs or models — discover or verify constants on the live target device.
7. **Gate every code change behind an env var.** Default `=1`, toggleable `=0` for identical-binary A/B testing. Revert regressions immediately and log them using `templates/experiment.md`.

---

## Progressive Disclosure Map (Load Only What Applies)

| Stage / Need | Reference to Read | Companion Script / Template |
| :--- | :--- | :--- |
| Physical bounds, roofline, I/O lower bounds, MLP | [bounds-and-physics.md](references/bounds-and-physics.md) | [roofline_io_bounds.py](scripts/roofline_io_bounds.py) |
| Correctness taxonomy, CIs, paired tests, interactions | [numerical-and-statistics.md](references/numerical-and-statistics.md) | [stats_validator.py](scripts/stats_validator.py) |
| Speculative decoding, prefix survival, Dinkelbach, MILP/KKT/SOSC, task-time, CVaR | [serving-and-speculative.md](references/serving-and-speculative.md) | [serving_optimizer.py](scripts/serving_optimizer.py), [speculative_analyzer.py](scripts/speculative_analyzer.py) |
| Algebraic rewrites, cost-aware fusion, aliasing, graph-cache stability | [graph-and-fusion.md](references/graph-and-fusion.md) | [experiment.md](templates/experiment.md) |
| Multi-fidelity kernel autotuning, VGPR/occupancy pruning, ISA checks | [kernel-and-autotuning.md](references/kernel-and-autotuning.md) | [hardware-model-profile.json](templates/hardware-model-profile.json) |
| Peak-liveness VRAM budgeting, mixed precision, power/clock elasticity | [memory-and-energy.md](references/memory-and-energy.md) | [energy_elasticity.py](scripts/energy_elasticity.py) |
| Multi-agent concurrent serving (`-np > 1`, TTFT/ITL/P95) | [multi-agent-serving.md](references/multi-agent-serving.md) | [benchmark-result.json](templates/benchmark-result.json) |
| **Hardware-specific constants** | [amd-rdna3.md](references/hardware/amd-rdna3.md), [nvidia-cuda.md](references/hardware/nvidia-cuda.md), [apple-metal.md](references/hardware/apple-metal.md) | — |
| **Model-architecture playbooks** | [moe-hybrid-gdn-qsa.md](references/models/moe-hybrid-gdn-qsa.md), [speculative-drafters.md](references/models/speculative-drafters.md) | — |

---

## Unified 12-Step Iterative Workflow

1. **Discover hardware & model constants:** Record device ceilings (shader streaming BW, FP16/INT8/FP8 matrix throughput, memory latency, register/LDS cliffs, power cap) and exact GGUF architecture/placement (`templates/hardware-model-profile.json`). Verify zero accidental CPU offload and confirm physical RAM residency (`--lazy-mode off` / `mincore`) for intentional host-resident tables.
2. **Establish reproducible populated baselines:** Measure cold prefill, incremental prefill, plain decode, and speculative decode across >= 3 distinct workloads (`coding`, `reasoning`, `tool_call`) at short, mid (e.g. `64K`), and max (e.g. `128K`) populated depths with fixed warmups and logged clocks/VRAM/GTT.
3. **Profile complete execution:** Measure host/CPU split first (with GPU graphs ON); then capture GPU kernel traces at target populated depth and verify top runtime families (`MatVecQ/MMQ`, `BLAS`, `Attention`, `Recurrent/GDN`, `Indexer/TopK`, `Norm/Elementwise`, `Quantize`).
4. **Derive hierarchical & I/O lower bounds (`roofline_io_bounds.py`):** Compute per-kernel `t_lower_bound`, `io_efficiency`, `time_efficiency`, `remaining_theoretical_speedup`, work-span $(W, D)$, and Little's Law required in-flight bytes.
5. **Diagnose active bottleneck regime (Decision Tree below):** Classify each hot operator as bandwidth-bound, compute/VALU-bound, launch/sync-bound, latency/MLP-bound, capacity-bound, or speculative-overhead-bound.
6. **Expose hidden cliffs (`t_verify(B)` & depth curves):** Sweep `B = 1..8` at `d = 0, 64K, 128K` to pinpoint dispatch cliffs, graph-cache resets, and $O(S)$ vs $O(1)$ crossover depth $S^*$.
7. **Generate & filter optimization candidates:** Apply algebraic rewrites, algorithmic alternatives, fusion partitioning, autotuning, or serving/speculative changes. Reject candidates that fail numerical validity, hardware feasibility, or Amdahl ROI (`priority = expected_e2e_gain * confidence / experiment_cost`).
8. **Solve serving & speculative subproblems (`serving_optimizer.py`, `speculative_analyzer.py`):** Explicitly label optimality type (`measured-set exact`, `MILP`, `local KKT surrogate`, `hardware bound`). Validate surrogates on held-out points and check true constrained SOSC on the active-constraint nullspace.
9. **Implement isolated, env-gated experiments:** One hypothesis per experiment (`templates/experiment.md`). Verify fusion firing rate in a trace before timing.
10. **Validate numerical correctness (`numerical-and-statistics.md`):** Run isolated double-precision reference checks (`max_abs_err`, `ULP`, `KL`/`logprob`) plus populated end-to-end checks under `strict` vs `experimental` mode.
11. **Measure performance, energy & statistical significance (`stats_validator.py`, `energy_elasticity.py`):** Paired/interleaved A/B runs with bootstrap CIs and factorial checks for interactions (e.g., flag × context depth, flag × VRAM). Revert and log any regression or `INCONCLUSIVE` complexity.
12. **Recompute headroom & check termination criteria:** Repeat Steps 3–11 until stopping criteria hold, then package optimal configurations into self-contained launchers with `--dry-run` verification.

---

## Bottleneck Decision Tree

- **Active weight-read `time_efficiency < 50%` AND high kernel count (`> 500/step`)?**
  → Launch/sync-bound. Load `graph-and-fusion.md`: verify GPU graph capture stability (`sched_graph_realloc`, chunk size), eliminate wasted work (anchor skip, vocab trim), fuse adjacent small ops while checking VGPR cliffs and trace firing counts.
- **Weight-read kernel `io_efficiency < 75%` with low launch overhead?**
  → Memory/MLP/VGPR-bound. Load `bounds-and-physics.md` + `kernel-and-autotuning.md`: check Little's Law in-flight bytes, `.vgpr_count` / scratch spills, vectorized loads (`b128`), non-temporal streaming loads, and `nwarps`/`rows_per_block` grid.
- **High `t_verify(B)` jump at $B \to B+1$ or adaptive drafting slower than fixed `n_max`?**
  → Speculative/dispatch cliff. Load `serving-and-speculative.md` + `models/speculative-drafters.md`: run `speculative_analyzer.py` for per-position survival, Dinkelbach $n^*$, Oracle ceiling, and graph-recapture audit.
- **Latency grows steeply with context $S$?**
  → $O(S)$ attention/indexer-bound. Load `models/moe-hybrid-gdn-qsa.md`: eliminate $O(S)$ mask materialization, test sparse tile-skipping / native indexed FA / RadiK selection, audit KV cache compression.
- **Prefill lags compute roof or `MCLK` elasticity is negative?**
  → Compute/power/dispatch-bound. Load `memory-and-energy.md` + `kernel-and-autotuning.md`: audit `MMQ` vs tuned `BLAS` crossover, fused `gate+up+GLU` MMA, and PPT/clock elasticity.
- **VRAM near cap (`< 500 MiB` free) or GTT spill `> baseline`?**
  → Capacity-bound. Load `memory-and-energy.md`: share target/draft scratch arenas, optimize peak liveness, run 0-1 Knapsack over `-ub`, drafter quant, KV quant, and vision offload.

---

## Experiment Termination Criteria (Fixed-Point Convergence)

Stop iterating and package production launchers when **all four** hold:
1. **Diminishing kernel ROI:** No remaining single-operator or local-subgraph candidate has a realistic Amdahl ceiling `> 1–2%` end-to-end without violating numerical strictness or rewriting the engine into full-layer persistent megakernels.
2. **Capacity / speculative equilibrium:** VRAM utilization is tightly packed with zero GTT spill (`>= safety margin`), and speculative `(drafter, n_max)` sits at the certified Dinkelbach/empirical optimum.
3. **Hardware cross-validation closes:** Empirical clock/power elasticity (`e_mclk`, `e_power`) agrees with the analytical hierarchical roofline breakdown, leaving no unexplained multi-millisecond mystery gaps.
4. **Full validation passes:** Final launchers pass `--dry-run`, zero GTT spill at max populated context, declared numerical correctness checks, and all rejected experiments are logged.
