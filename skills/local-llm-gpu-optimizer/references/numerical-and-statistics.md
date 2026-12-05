# Numerical Correctness & Statistical Validation

Every optimization must satisfy **both** a declared numerical correctness class and a statistically validated performance comparison.

---

## 1. Six-Level Numerical Correctness Taxonomy

Greedy text parity alone is insufficient: in large sparse MoE or deep recurrent (GDN/SSM) models, a `0.5 ULP` (`~1e-9`) change in floating-point reduction order at layer 0 can flip an 8th-ranked router expert after ~30 tokens, changing downstream greedy text even when the kernel is mathematically exact. Conversely, a 16-token greedy match can hide subtle logit corruption at long context depths.

Explicitly declare the target classification for every optimization:

| Level | Class | Guarantee | Primary Verification Method |
| :--- | :--- | :--- | :--- |
| **C1** | **Algebraic equivalence** | Exact equality in $\mathbb{R}$ (differs only by FP reassociation/FMA) | Symbolic proof + isolated GPU vs `f64` CPU check |
| **C2** | **Bit-exact equivalence** | Identical IEEE-754 bit patterns (`0 ULP`) | Elementwise `memcmp` / `max_ulp == 0` |
| **C3** | **Bounded numerical error** | Explicit error tolerance on outputs & states | `max_abs_err <= eps_a`, `max_rel_err <= eps_r`, `RMSE`, `cosine >= 0.99999` |
| **C4** | **Greedy token parity** | Identical token sequence under `--temp 0 --seed 42` | Exact SHA-256 of `llama-server /completion` JSON `"content"` (`>= 256` tok, multi-workload, populated depth) |
| **C5** | **Sampling equivalence** | Target probability distribution preserved | Top-K agreement, logit rank correlation, `KL(p_ref || p_opt) < 1e-4` |
| **C6** | **Quality equivalence** | Quantified quality-speed trade-off (lossy quant/pruning) | Perplexity (`PPL`), held-out coding/reasoning/tool-call accuracy suite |

### Strict Mode vs. Experimental Mode
- **Strict mode (default for production):** Requires **C2** (bit-exact) or **C1 + C3** (`<= 1e-6` isolated kernel error vs `f64` CPU reference + `C4` or verified router-tie-only divergence + zero degradation in acceptance/perplexity). Never allow approximate pruning, silent target-weight quant changes, or unchecked alias UB (`__restrict__` on aliasing pointers).
- **Experimental mode (explicit opt-in):** Permits **C6** trade-offs (e.g., target mixed-precision requantization, aggressive tile skipping, aggressive vocab trim) only when quality loss and speedup are jointly quantified and gated behind an explicit non-default flag.

### Mandatory Isolated Kernel Check (Preventing Silent Bugs)
Whenever a fused kernel changes greedy SHA (even if output text looks coherent):
1. Compare the kernel's output tensor directly against a **double-precision (`f64`) CPU reference** across **all layers and all batch positions (`t = 0 .. B-1`)**, not just `t = 0` or layer 0!
2. If `max_abs_err > 1e-4`, **there is a real bug** (alignment, stride, reduction width, aliasing, or wrong matched node) — fix it before benchmarking.
3. Also verify against `GGML_CUDA_DISABLE_FUSION=1` to distinguish real errors from baseline MoE/GDN sensitivity to `1 ULP` ordering.
4. **CLI trap:** Never parse interactive CLI stdout for parity; always read `llama-server /completion` JSON `"content"`.

---

## 2. Reproducible Benchmark Protocol

Before collecting A/B data:
1. Lock hardware & software identifiers (driver, compiler, commit hash, GPU clocks/power profile, model GGUF).
2. Run a short warmup (captures GPU graphs and brings `SCLK`/`MCLK` out of idle `~100 MHz` DPM states).
3. Interleave A and B runs (`A, B, A, B, ...` or randomized paired blocks) to neutralize thermal drift.
4. Keep **identical populated context depth** (`cache_n`), **identical workloads** (`coding`, `reasoning`, `tool_call`), and record: `prompt_tps`, `pred_tps`, `pred_ms`, `ms_per_step`, `draft_n`, `draft_acc`, `E[A]`, peak `VRAM`, peak `GTT`, effective `SCLK/MCLK`, `power_W`, `temp_C`, and output SHA.
5. **Speculative comparison hygiene:** Because a 1-ULP change can alter `draft_acc` slightly on short 256-token runs, **always compare both `t/s` AND `ms/step` (plus pure `llama-bench -p B -n 0 -r 8` verification latency)** so acceptance noise is not mistaken for kernel speedup.

---

## 3. Statistical Validation (`scripts/stats_validator.py`)

Never declare a `+0.5%` gain confirmed when run-to-run variation is `2%`. For paired differences $d_i = T_B^{(i)} - T_A^{(i)}$ across $n$ repetitions or workloads:

1. Compute mean $\bar{d}$, median, `MAD`, paired `SE`, Student-$t$ 95% CI, and non-parametric **bootstrap 95% CI** (`10,000` resamples).
2. When comparing multiple candidates against a baseline simultaneously, apply **Holm–Bonferroni** multiple-comparison correction.
3. Classify every result using strict decision rules:
   - **`CONFIRMED_WIN`**: 95% CI strictly `> 0` AND practical effect `>= +0.5%` (or `>= -0.1 ms/step`) AND zero spill/correctness failure.
   - **`LIKELY_WIN`**: Point estimate `> +0.5%`, 90% CI `> 0` but 95% CI crosses 0 → increase repetitions (`r = 5..10`) before keeping.
   - **`INCONCLUSIVE`**: 95% CI spans 0 (e.g., `DF2-Q8_0` vs `Q6_K`: `+0.25 t/s`, 95% CI `[-2.98, +3.47] t/s`, `p = 0.77`) → **prefer the simpler / lower-VRAM configuration**.
   - **`CONFIRMED_REGRESSION`**: 95% CI strictly `< 0` → revert immediately and log root cause.

---

## 4. Factorial Interaction Analysis

Never assume optimizations combine additively. Test `2^k` (or fractional-factorial) combinations whenever two knobs touch coupled resources:
- **Graph chunk size × Context depth:** Small chunks can win at `d=0` (`+3.4 t/s`) while regressing at populated `64K/128K` (`-3.3 t/s`, `+34 MiB` VRAM).
- **Fusion × VGPR occupancy:** Fusing an epilogue into a register-heavy kernel (`MMVQ + SCALE`) can cross an occupancy cliff and regress end-to-end even while removing 80 launches/step.
- **Drafter quant × Micro-batch `-ub` × VRAM cap:** Upgrading drafter precision can force `-ub 512 → 256` at `128K`, losing far more prefill time than the drafter saves in decode.
