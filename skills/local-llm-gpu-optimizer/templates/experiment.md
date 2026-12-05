# Experiment Card: `<candidate_id> — <short title>`

- **Date / Commit:** `YYYY-MM-DD` | Base commit: `<sha>` | Env flag: `<ENV_VAR=1>` (default `1`)
- **Hardware & Model:** `<GPU, arch, driver, clocks/PPT>` | `<Model GGUF, KV quant, Drafter, ctx/depth>`
- **Correctness Mode & Class:** `strict` / `experimental` | Required class: `C1/C2/C3/C4/C5/C6`

## 1. Hypothesis & Profiling Evidence
- **Hypothesis:** What work, I/O, or latency is eliminated, and why does it beat the current path?
- **Current Implementation:** File(s), line(s), and kernel/dispatch currently running.
- **Profiling Evidence:** `%` runtime share, call count/step, and `io_efficiency` / `time_efficiency` from trace.

## 2. Mathematical Formulation & Lower Bound
- **Exact Formulation / Rewrite:** Equations, complexity change, or resource model.
- **Theoretical Ceiling (Amdahl / Roofline / Pebble Game):** Max possible end-to-end gain (`%` and `ms/step`).
- **Predicted Speedup & Resource Impact:** Expected `Δt/s`, `ΔVRAM MiB`, `ΔVGPR / occupancy tier`, `Δpower W`.

## 3. Implementation & Firing Verification
- **Strategy:** Minimal reversible change gated by `<ENV_VAR>`.
- **Compiler / ISA Check:** `.vgpr_count = __`, `.private_segment_fixed_size = 0`, warnings = `0`.
- **Trace Firing Audit:** Confirmed `launches(new_kernel) = __` (`100%` of expected calls).

## 4. Numerical Correctness Validation
- **Isolated Reference Check (vs `f64` CPU):** `max_abs_err = __`, `max_rel_err = __`, `max_ulp = __` across all layers & batch positions.
- **End-to-End Check (`--temp 0 --seed 42`, `llama-server /completion` JSON):** `d=0`, `64K`, `128K` hashes / KL / acceptance parity.

## 5. Benchmark Protocol & Statistical Results
- **Protocol:** Interleaved A/B (`=0` vs `=1`), `r = __` reps, populated depth `cache_n = __`, recorded clocks/temp/power.

| Workload / Regime | Baseline (`=0`) | Candidate (`=1`) | Delta (`%` / `ms/step`) | 95% CI | VRAM / GTT | Verdict |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| `d=0` (`pp` / `tg` / `spec`) | | | | | | |
| `64K` populated (`cod/rea/tool`) | | | | | | |
| `128K` populated (`cod/rea/tool`) | | | | | | |

- **Statistical Classification (`stats_validator.py`):** `CONFIRMED_WIN` / `LIKELY_WIN` / `INCONCLUSIVE` / `CONFIRMED_REGRESSION`
- **Energy Impact:** `ΔW`, `Δtok/J`.

## 6. Post-Mortem & Final Decision
- **Prediction vs. Measurement Explanation:** Why did actual gain match or differ from the bound?
- **Decision:** `ACCEPT (commit + default ON)` | `KEEP EXPERIMENTAL (default OFF)` | `REJECT & REVERT`
- **Lessons / Do-Not-Repeat Condition:** What would have to change materially to revisit this idea?
