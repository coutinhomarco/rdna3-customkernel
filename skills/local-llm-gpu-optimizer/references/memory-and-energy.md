# Memory Optimization, VRAM Budgeting & Energy / Hardware Elasticity

Use this reference with `scripts/energy_elasticity.py` to maximize usable context/batch headroom with zero host spill and to diagnose physical bottlenecks via power/clock elasticity.

---

## 1. Peak-Liveness VRAM Budgeting

Model **peak live VRAM** rather than a naive sum of nominal sizes:

$$M_{\text{peak}} = M_{\text{weights}} + M_{\text{kv}}(S) + M_{\text{recur}}(B) + M_{\text{drafter}} + M_{\text{scratch,peak}}(u, B) + M_{\text{graphs}} + M_{\text{vision}} + M_{\text{alloc}} \le M_{\text{total}} - M_{\text{safe}}$$

### High-ROI Lossless Memory Wins
1. **Skip unused weight layers:** Never load native MTP/auxiliary layers when an external drafter (e.g., DFlash2) is active.
2. **Share non-overlapping scratch arenas (`LLAMA_SHARE_DRAFT_SCRATCH=1`):** Target and drafter never execute concurrently; ref-counted buffer sharing in `ggml_gallocr` saves `174–463 MiB` with `0 ULP` impact.
3. **Host-resident tables (`--lazy-mode off`):** Large embedding/n-gram tables (e.g., 11 GiB PLE) belong in pinned/populated host RAM (`MAP_POPULATE`), verified via `mincore` / `VmRSS` / disk-read bytes (`< 1 MiB` during decode).
4. **Separate baseline GTT from spill:** Record idle/driver GTT baseline (e.g., `~170 MiB` on Linux AMDGPU); treat any growth above `baseline + 64 MiB` during allocation or prefill as **GTT spill (infeasible)**.

### Mixed-Precision Knapsack Allocation
Rank every discrete VRAM upgrade (`-ub 256 → 512`, drafter `Q4_K_M → Q6_K → Q8_0`, KV `q5_0/q4_0 → q8_0`, GPU vision `mmproj-Q8_0`) by **utility per `100 MiB`** under $M_{\text{total}} - M_{\text{safe}}$:
- **Never assume smaller bpw = faster kernel:** Dequantization VALU cost, alignment, and `mmq_few` vs `mmvq` dispatch thresholds can make `Q6_K` or `Q4_K` faster than a lower-bit format.
- **Strict vs. Experimental boundary:** Quantizing KV cache or target trunk weights is a **quality-speed trade-off (C6)**; quantizing a drafter (`Q4_K_M`, `Q6_K`, `Q8_0`) preserves exact target output distribution (C5) while only changing acceptance rate `E[A]` and draft latency.

---

## 2. Energy-Aware Analysis & Hardware Elasticity (`scripts/energy_elasticity.py`)

Integrate sampled GPU power (`>= 2 Hz` from `hwmon/power1_average`, `nvidia-smi`, or `powermetrics`) over each measured request window:

$$E_{\text{tok}} = \frac{\int P_{\text{GPU}}(t)\,dt}{N_{\text{emitted}}} \;\; [\text{J/tok}], \qquad \text{Efficiency} = \frac{1}{E_{\text{tok}}} \;\; [\text{tok/J}]$$

### Hardware Elasticity as an Independent Roofline Diagnostic
Perform small, stable perturbations in power cap ($P$), core clock ($f_c$), and memory clock ($f_m$) within supported operating limits, and compute local log-elasticities:

$$\varepsilon_m = \frac{\Delta \ln T}{\Delta \ln f_m}, \qquad
  \varepsilon_c = \frac{\Delta \ln T}{\Delta \ln f_c}, \qquad
  \varepsilon_P = \frac{\Delta \ln T}{\Delta \ln P}$$

**Diagnostic interpretation:**
- **$\varepsilon_m \approx 0.8..1.0$:** Pure VRAM bandwidth-bound.
- **$\varepsilon_m \approx 0.25..0.40$ (e.g., `0.33` on RX 7900 XT decode):** Only ~33% of step time is VRAM-bandwidth-bound; the rest is launch/sync/compute/attention latency — **directly cross-validates your hierarchical roofline!**
- **$\varepsilon_m < 0$ (e.g., `-0.12` on prefill under a fixed PPT cap):** Compute/power-bound! Raising memory clock consumes extra DRAM/controller watts, stealing PPT headroom from core clock!
- **$\varepsilon_m$ drops sharply on a raw streaming BW kernel (`< 0.5`):** **GDDR6 EDC / memory error retry** is active — back off memory clock by one step immediately!
- **Low power draw != underutilization:** Distinguish eliminated work (good: higher `tok/J`, higher `t/s`) from host-sync bubbles, launch starvation, or low MLP (bad: lower `t/s`, higher `J/tok`).

Construct a **Pareto frontier** over `(throughput_tps, tokens_per_joule, free_vram_mib)` rather than blindly maximizing peak watts.
