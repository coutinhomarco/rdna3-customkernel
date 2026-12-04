---
name: local-llm-gpu-optimizer
description: >-
  Systematic end-to-end methodology for optimizing local LLM inference
  (llama.cpp / custom CUDA, HIP/ROCm, Metal, or Vulkan backends) to the
  hardware limits of any GPU. Use when the user asks to benchmark, profile,
  tune, or write custom kernels/serving configurations for local LLM inference,
  long-context (32K-128K+) serving, speculative decoding (MTP, DFlash/DFlash2,
  n-gram), VRAM budgeting, or mathematical serving-space optimization (0-1 ILP,
  Pareto frontier, Knapsack, CVaR, KKT/Newton, and asymptotic roofline analysis).
---

# Local LLM GPU Inference Optimizer

A hardware-agnostic, evidence-driven runbook for squeezing maximum **correct, reproducible** throughput and context capacity out of any local GPU (AMD RDNA3/RDNA4/CDNA via HIP/ROCm, NVIDIA Turing–Blackwell via CUDA, Apple Silicon via Metal, or Vulkan).

---

## Non-Negotiable Rules

1. **Measure real populated context depth, not just `-c` allocation.** An empty 128K KV buffer behaves nothing like 120K populated tokens. Always prefill to target depth before measuring decode, incremental prefill, or speculative acceptance.
2. **Track both Device VRAM and Host/GTT spill.** On ROCm/Linux check `/sys/class/drm/card*/device/mem_info_vram_used` and `mem_info_gtt_used`; on CUDA check `nvidia-smi`; on Metal check unified memory wired/swap pressure. Any silent spill to system RAM invalidates a "fits in VRAM" claim.
3. **Preserve strict greedy parity (`--temp 0 --seed 42`).** Diff actual generated text (prefer `llama-server` `/completion` JSON `"content"` over CLI stdout/stderr redirection, as interactive CLIs often print responses to stderr). Reject or revert regressions immediately and log why.
4. **Profile before coding.** Never optimize an isolated kernel before measuring `%` runtime share at target depth and computing its Amdahl ceiling.
5. **Never blindly port ISA assumptions.** Wave32 vs Wave64, register/occupancy cliffs, WMMA/MFMA/Tensor Core operand layouts, and BLAS heuristics differ sharply across GPUs. Verify instruction support and occupancy on the target device first.
6. **Gate every code change behind an env var.** Default enabled (`=1`), toggleable (`=0`) so A/B benchmarks run on the exact same binary.

---

## Phase 1: Hardware, Backend & Model Audit

Collect ground-truth constants before tuning anything:

1. **Hardware Roofline & Limits**
   - Record GPU ISA/arch, CU/SM count, warp/wavefront size (`32` or `64`), total VRAM, nominal & measured shader memory-bandwidth roof (`BW_eff`), peak FP16/INT8/FP8 matrix throughput (`P`), register-file occupancy cliffs (e.g., RDNA3 `96 / 128 / 192 / 256` VGPRs), host RAM, and NVMe speed.
   - Compute hardware ridge points: $I^* = P / BW_{\text{eff}}$ (FLOPs/byte).
2. **Exact Model Architecture & Tensor Placement**
   - Inspect GGUF metadata (e.g., via `gguf.GGUFReader`) for exact `L`, attention vs recurrent/SSM layer counts, MoE `E` / active `k_e`, KV heads, head dim, sparse-attention `top_k` / `compress_ratio`, and drafter specs (`L_d`, sliding window `W`, `block_size`).
   - Audit tensor placement (`-lv 4` or loader logs): confirm **zero** transformer/expert/router tensors accidentally landed on CPU.
   - Check large host-resident tables (e.g., PLE/n-gram embeddings): verify physical RAM residency (`mincore` / `VmRSS` / disk read bytes). If `--lazy-mode auto` pages from SSD on every token, switch to `--lazy-mode off` (`MAP_POPULATE`) if host RAM allows.
   - Check for **unused weight layers** loaded in VRAM (e.g., native MTP layers when using an external drafter) and verify they are skipped.

---

## Phase 2: End-to-End Profiling (Host Split + GPU Kernels)

1. **Measure Host/CPU Split First (with GPU Graphs ON)**
   - Before attempting async CPU/GPU overlap, time CPU-side lookups/transfers with graphs enabled. If `< 1%` of step time once resident in RAM, close host-overlap work and focus on GPU.
2. **Capture GPU Kernel Profile at Target Populated Depth**
   - Run a kernel-level trace (ROCm `rocprof` or `LD_PRELOAD` HIP event tracer with graphs disabled; CUDA `nsys`/`ncu`; Metal Instruments) separately for **Prefill** (`pp2048` at target `-ub`) and **Decode** (`tg64` at `d=0` and populated `d=64K/128K`).
   - Demangle symbols (`c++filt`) and group into families: `MMQ / MatVecQ`, `BLAS / GEMM`, `FlashAttention`, `SSM / GDN / Conv`, `Sparse Indexer / TopK`, `Norm / HC / Elementwise`, `Quantize`.
   - Record `%` share and call count per family to locate the true bottleneck.

---

## Phase 3: Asymptotic & Roofline Decomposition

Build an exact Big-$\Theta$ table (FLOPs, VRAM/PCIe IO bytes, VRAM/RAM space, arithmetic intensity $I$) as a function of context depth $S$, micro-batch $B$, layers $L$, hidden size $d$, experts $(E, k_e)$, sliding window $W$, and draft depth $n$.

Partition the system into **4 weakly coupled subproblems** by scaling invariant so each can be optimized independently:

1. **$O(n)$ — Speculative Decoding & Verification:** Drafter cost vs target verification $t_{\text{verify}}(B = n + 1)$ and expected accepted tokens $\mathbb{E}[A(n)]$. Highest decode multiplier once single-token `MatVecQ` approaches `BW_eff`.
2. **$O(B)$ — Prefill GEMM & MoE:** Compare per-expert effective batch $B_{\text{eff}} = B \cdot k_e / E$ against the hardware ridge point $I^*$. Identify `MatVecQ -> MMQ` and `MMQ -> BLAS` crossover thresholds.
3. **$O(1)$ in $S$ — Single-Token Decode Trunk:** Bandwidth-bound weight reads (`MatVecQ`) plus launch-bound elementwise/norm/routing tail.
4. **$O(S)$ — Long-Context Attention, Indexer & KV Cache:** Compute both VRAM growth (`bytes/tok`) and empirical latency slope (`ms / 100K tok`) to derive the crossover depth $S^*$ where $O(S)$ equals $O(1)$.

---

## Phase 4: Verification Cost Curve & Multi-Workload Matrix

1. **Expose Hidden Batch Cliffs (`t_verify(B)`):**
   - Run `llama-bench -p 1,2,3,4,5,6,7,8 -n 0 -r 3` at `d = 0`, `64K`, and `128K`.
   - Convert to `ms/eval = 1000 * B / tps` and inspect $\Delta t(B-1 \to B)$. Sharp non-linear jumps (e.g., `+20%` at `B = 4 -> 5`) pinpoint dispatch cliffs (MoE `MMVQ -> MMQ` cutoffs, indexer batch limits, or fused-kernel batch caps).
   - Run a kernel profile diff between `B` and `B+1` across any cliff to identify the exact offending kernels in seconds.
2. **Multi-Workload Populated Matrix (`llama-server`, `--temp 0 --seed 42`):**
   - Pre-populate KV cache to target depth (`--cache-prompt`), then measure at least **3 distinct workloads** (`256+` tokens each):
     1. **Coding** (grounded in the cached context)
     2. **Reasoning** (chain-of-thought / math)
     3. **Structured Output / Tool Calls** (JSON schemas)
   - Sweep feasible combinations of: Plain (`n=0`), Native MTP, external drafters (e.g., DFlash/DFlash2 across `Q4_K_M`, `Q6_K`, `Q8_0`), hybrid `ngram-mod + drafter`, `n_max`, `-ub`, adaptive confidence thresholds (`--spec-draft-p-min`), and CPU vs GPU vision.
   - Record per config: `pp t/s`, per-workload `tg t/s`, `draft_n`, `draft_acc`, $\mathbb{E}[A]$, `ms/step`, `VRAM`, `GTT/spill`, and text parity.
   - **Check GPU Graph Capture Stability:** If variable-length adaptive drafting (`p_min > 0`) runs slower than fixed `n_max` at the same effective `n` and `E[A]`, verify whether varying `B = n_t + 1` is invalidating a single-slot CUDA/HIP Graph cache (`gamma ~ 5-6 ms/step`).

---

## Phase 5: Mathematical Optimization of the Serving Space

Write a reproducible Python script over the measured JSON dataset to solve four complementary models:

1. **Exact 0–1 ILP & 3D Pareto Frontier**
   - Binary variables for context $c$, micro-batch $u$, speculative `(method, nmax)` pair, vision mode $v$, kernel flags $f_k$, and host residency $p$ (linearizing any coupled terms like `ctx * mtp_kv` via McCormick/Fortet inequalities).
   - Hard constraints: SOS1 mutual exclusion, `VRAM <= VRAM_total - M_safe`, `GTT_spill == 0`, host RAM cap, exact target verification.
   - Solve for multiple weight profiles (Balanced, Coding, Reasoning, Tool-Call, Prefill-heavy) and extract the non-dominated **3D Pareto frontier** `(mean_decode, prefill, free_VRAM)`.
2. **Sensitivity & Shadow Prices**
   - Compute exact marginal gains at the optimum:
     - $\frac{\partial T}{\partial \mathbb{E}[A]} = \frac{1000}{t_{\text{step}}}$ (value of `+0.1` accepted tok/step)
     - $\frac{\partial T}{\partial t_{\text{step}}} \approx -\frac{T^2}{1000(1 + \mathbb{E}[A])}$ (value of `-1 ms` verification latency)
     - Marginal prefill/decode value per `+100 MiB` VRAM freed (especially where it unlocks a larger `-ub` or higher-precision drafter).
3. **Stochastic / Robust Optimization (`CVaR`) & 0–1 Knapsack**
   - Compute worst-workload floor ($\text{CVaR}_{1/3} = \min_\omega T(x, \omega)$) and variance across `{coding, reasoning, tool_call}` to check whether the average optimum is also robust.
   - Rank every discrete VRAM consumer (`-ub` jump, drafter quant upgrade, KV quant upgrade, GPU vision) by `utility / 100 MiB` under the VRAM cap.
4. **Continuous KKT + Primal-Dual Newton Search**
   - Fit smooth concave/convex surrogates to measured data: acceptance $A(n) = A_{\max}(1 - e^{-\beta n})$, step latency $T_{\text{step}}(n)$ (both current cliff and post-cliff-fix), drafter size-quality tradeoff $g(m_d)$, and prefill $P(u) = P_{\max}(1 - e^{-\alpha u})$.
   - Solve the KKT system ($\nabla_x \mathcal{L} = 0$, $g_j \le 0$, $\lambda_j \ge 0$, $\lambda_j g_j = 0$, SOSC $\nabla^2_{xx}\mathcal{L} \succ 0$) via Primal-Dual Interior-Point Newton (`||r_KKT|| < 1e-9`).
   - **Why this matters:** The continuous optimum often reveals **untested intermediate points** (e.g., $m_d^* \approx 330\text{ MiB} \implies$ quantize drafter to `Q6_K` between `Q4_K_M` and `Q8_0`) and quantifies exact KKT multipliers $\lambda_{\text{VRAM}}^*$ when VRAM binds.

---

## Phase 6: Targeted Kernel & Runtime Implementation Loop

Attack bottlenecks strictly in ROI order, validating every change with A/B benchmarks (`env=0` vs `env=1`) and greedy parity:

1. **Zero-code / High-ROI Runtime Wins:** Physical RAM residency (`--lazy-mode off`), skipping unused MTP layers, unlocking larger `-ub` from freed VRAM, testing KKT-predicted drafter quantizations (`Q6_K`/`Q8_0`/`Q4_K_M`), and sliding-window drafters (`O(1)` KV in $S$).
2. **Speculative Verification & Graph Pool:** Eliminate `t_verify(B)` cliffs (raise MoE `MMVQ` max batch for sparse MoEs, chunk sparse indexers cleanly to `B <= 8` without extra register pressure, extend fused scale/gate kernels to `B <= 8`), and key the GPU Graph map by `(first_node_ptr, n_nodes, tensor_shapes)` with an LRU cap (`<= 16`) so variable batches replay captured graphs.
3. **Prefill Throughput:** Offline per-shape BLAS/Tensile/cuBLASLt solution autotuning for hot GEMM shapes; enable fused `gate + up + GLU` in quantized MMA (`MMQ`) for the model's exact weight quant types when the architecture's MMA C-tile pairs up/gate rows in-lane.
4. **Decode Tail Fusions:** Fuse adjacent small kernels (`MUL_MAT_VEC_Q + SCALE`, `MUL_MAT(F32, 1-row) + SIGMOID`, norm+quantize) **only** when register count stays strictly within the target GPU's occupancy tier.
5. **Revert Failures Cleanly:** Any change that slows down end-to-end throughput, causes GTT spill, increases register spills, or breaks greedy parity must be reverted and recorded in a rejected-experiments table.

---

## Phase 7: Production Packaging & Verification

1. **Self-Contained Launchers:** Encode the optimal ILP/KKT configuration per context tier (`64K`, `128K`, `--vision-gpu`, fallback `--mtp` / `--no-spec`) into clean shell launchers with `--dry-run` support and environment-variable overrides.
2. **Final Validation Checklist:**
   - Verify `--dry-run` for every mode/flag combination.
   - Verify exact greedy parity (`--temp 0`) on the final binary.
   - Verify zero GTT/host spill at maximum populated context.
   - Save raw benchmark JSONs, solver scripts, consolidated diff/patch, and a before-vs-after summary table so every claim is 100% reproducible.
