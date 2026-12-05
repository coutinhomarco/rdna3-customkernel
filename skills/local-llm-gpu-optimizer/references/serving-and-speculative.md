# Speculative Decoding & Mathematical Serving Optimization

Use this reference with `scripts/speculative_analyzer.py` and `scripts/serving_optimizer.py` to optimize speculative policies and discrete/continuous serving parameters rigorously.

---

## 1. Exact Speculative Throughput & Cycle Cost

Optimize the long-run ratio of useful emitted tokens to complete cycle time — **never** maximize acceptance rate independently of cycle cost:

$$T_{\text{spec}} = \frac{\mathbb{E}[\text{emitted\_tokens}]}{\mathbb{E}[t_{\text{cycle}}]}
  = \frac{1 + \mathbb{E}[A(n)]}{t_{\text{draft}}(n_{\text{block}}) + t_{\text{verify}}(B) + t_{\text{rollback}} + t_{\text{graph/sync}}}$$

Validate `emitted = 1 + accepted` against actual EOS/truncation/replay behavior. Account for **all** cost terms: drafter forward pass, target verification ($B = n + 1$), KV/recurrent state rollback, graph lookup/recapture (`sched_graph_realloc` + warmup resets), sampling, and host synchronization.

### Conditional Prefix Survival (Position-Specific)
Model per-position conditional acceptance rather than assuming constant geometric hazard:

$$p_i = P(\text{tok}_i \text{ accepted} \mid \text{prefix}_{1..i-1} \text{ accepted}), \qquad
  S_k = P(A \ge k) = \prod_{i=1}^{k} p_i, \qquad
  \mathbb{E}[A(n)] = \sum_{k=1}^{n} S_k$$

- **Censoring warning:** Under adaptive truncation (`n_t < n_max`), positions `> n_t` were never verified and must be treated as right-censored, not rejected.
- **Sunk-cost distinction:** For **parallel block drafters** (DFlash/DFlash2), `t_draft(n_block)` runs on the full `n_max + 1` block *before* confidence truncation. Reducing `B` at verification saves only `t_verify`, not `t_draft`. For **autoregressive drafters** (MTP, draft LLM), both `t_draft` and `t_verify` scale with $n_t$.

### Dinkelbach Fractional Programming & Oracle Ceiling
To find exact $x^* = \arg\max_x R(x)/C(x)$:
1. Initialize $\lambda_0 = R(x_0)/C(x_0)$.
2. Solve $x_k = \arg\max_x [R(x) - \lambda_k C(x)]$.
3. Stop when $R(x_k) - \lambda_k C(x_k) \le \varepsilon$; otherwise set $\lambda_{k+1} = R(x_k)/C(x_k)$.
- For small discrete $n \in \{0..8\}$, Dinkelbach converges in 2–3 iterations and directly yields the **marginal value threshold**: proposing one extra draft token at position $k$ is profitable **if and only if**:
  $$S_k > \lambda^* \cdot \Delta t_{\text{cycle}}(k - 1 \to k)$$
- **Oracle ceiling test (mandatory before building adaptive policies):** Compute the **Verify-Confirm Oracle** throughput (assuming exact knowledge of $A$, verifying $B = \min(A+2, n_{\max}+1)$ with `0 ms` graph-miss overhead). If the oracle ceiling beats fixed $n^*$ by `< 2–3%`, **do not invest** in complex adaptive/bandit policies on that drafter architecture.

### Confidence Calibration
Raw drafter softmax probability is **not** calibrated acceptance probability $P(\text{target accepts} \mid q_{\max})$. Before deploying any threshold policy (`p_min`), log `(drafter_conf, accepted)` pairs and measure **Brier score** and **Expected Calibration Error (ECE)**; apply temperature scaling or isotonic regression if uncalibrated.

---

## 2. Rigorous Serving Optimization (`scripts/serving_optimizer.py`)

### 2.1 Mandatory Optimality Labeling
Every solver output **must** declare its exact optimality class:
- `best_observed`: Best among measured configs.
- `exact_measured_enumeration`: Exact optimum over a finite measured feasible set $|F|$ (do **not** mislabel simple filtering as a global MILP over unmeasured combinations!).
- `milp_combinatorial`: Exact MILP (`scipy.optimize.milp` / CP-SAT) over an explicit combinatorial model with pairwise interaction terms.
- `local_kkt_surrogate`: Local KKT optimum of a fitted continuous surrogate (not a global certificate unless convexity is proven).
- `hardware_lower_bound`: Physical roofline / I/O bound.

### 2.2 Task-Completion Time Objective (Not Arbitrary Weights)
Replace arbitrary scalarized throughput weights (`w_pp = 0.02`) with real **workload task-completion time**:

$$T_{\text{task}}(x) = \frac{N_{\text{cold}}}{P_{\text{cold}}(x)} + \frac{N_{\text{inc}}}{P_{\text{inc}}(x)} + \frac{N_{\text{out}}}{D_{\text{dec}}(x)} + T_{\text{tool}} + T_{\text{overhead}}$$

Support concrete workflow profiles:
- **Interactive coding:** `(N_cold=0, N_inc=1500, N_out=400)` at populated `64K`
- **Long-context reasoning:** `(N_cold=0, N_inc=500, N_out=1500)` at populated `64K/128K`
- **Tool-heavy agentic:** `(N_cold=0, N_inc=2000, N_out=250)` across `10` turns
- **Cold document analysis:** `(N_cold=60000, N_inc=0, N_out=500)`

### 2.3 Validated Continuous KKT & Constrained SOSC
When fitting smooth surrogates $f(x)$ to suggest untested intermediate points (e.g., intermediate drafter quantization `Q6_K`):
1. **Identifiability check:** Require strictly more measured data points than fitted parameters (`n_pts > n_params`); report leave-one-out / held-out `RMSE` and `R^2`.
2. **True constrained SOSC:** Never check only unconstrained eigenvalues of $\nabla^2_{xx}\mathcal{L}(x^*)$. Let $A_{\text{act}}$ be the Jacobian of active constraints at $x^*$ and $Z$ an orthonormal basis for $\ker(A_{\text{act}})$. Constrained SOSC holds iff the **reduced Hessian** $Z^\top \nabla^2_{xx}\mathcal{L}(x^*) Z \succ 0$!
3. **Multistart + backtracking + discrete guard:** Run multistart primal-dual interior-point Newton with merit backtracking, report bootstrap CIs on $x^*$, and **never** interpolate blindly across discrete quantization formats that trigger different GPU kernel dispatch paths (e.g., `Q4_K`/`Q5_K` `mmq_few` vs `Q6_K`/`Q8_0` `mmvq`).

### 2.4 General Stochastic / Robust Optimization (`CVaR`)
For weighted workload scenarios $\{(w_s, T_s)\}_{s=1}^M$ ($\sum w_s = 1$) and tail level $\alpha \in (0, 1]$:
- Compute exact discrete $\text{CVaR}_\alpha$ (expected value over the worst $\alpha$-probability mass of throughput, or worst $\alpha$-tail of task time) via Rockafellar–Uryasev linear formulation.
- Note that $\text{CVaR}_{1/3} = \min_s T_s$ holds **only** for 3 equiprobable scenarios — never generalize that shortcut to unequal weights or $M \ne 3$.
