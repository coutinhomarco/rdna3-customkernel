#!/usr/bin/env python3
"""Speculative Decoding Mathematical Analyzer:
  - Conditional prefix survival P(A >= k) & position hazards p_i
  - Exact Dinkelbach fractional programming for optimal n*
  - Verify-Confirm Oracle upper bound (parallel block drafter vs autoregressive drafter)
  - Optional confidence calibration metrics (Brier score & ECE).

Usage:
  python3 speculative_analyzer.py --post-json path/to/post_64k.json --plain-ms 12.42
"""
import argparse
import json
import math
import numpy as np


def dinkelbach_fixed_n(e_a: dict[int, float], t_step: dict[int, float]) -> dict:
    lam = 0.05  # tok/ms
    trace = []
    n_star = 0
    for it in range(15):
        aux = {n: (1.0 + e_a[n]) - lam * t_step[n] for n in sorted(e_a)}
        n_star = max(aux, key=aux.get)
        val = aux[n_star]
        lam_next = (1.0 + e_a[n_star]) / t_step[n_star]
        trace.append({"iter": it, "lambda_tps": round(lam * 1000.0, 2), "n": n_star, "aux": round(val, 6), "next_tps": round(lam_next * 1000.0, 2)})
        if abs(val) < 1e-9:
            break
        lam = lam_next
    return {"n_star": n_star, "optimal_tps": round(lam * 1000.0, 2), "iterations": trace}


def calibration_metrics(confs: list[float], accepted: list[int], n_bins: int = 10) -> dict:
    c = np.asarray(confs, dtype=float)
    y = np.asarray(accepted, dtype=float)
    brier = float(np.mean((c - y) ** 2))
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (c >= lo) & (c < hi if b < n_bins - 1 else c <= hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(y[m])) - float(np.mean(c[m])))
    return {"brier": round(brier, 5), "ece": round(ece, 5), "n": int(len(c))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Speculative Decoding Prefix Survival, Dinkelbach & Oracle Bound")
    ap.add_argument("--post-json", required=True, help="JSON with fixed-n and adaptive speculative rows (e.g. post_64k.json)")
    ap.add_argument("--spec-prefix", default="DF2-Q6 nmax=", help="Label prefix for fixed-n curve")
    ap.add_argument("--plain-ms", type=float, default=12.42, help="Plain B=1 target step time (ms)")
    ap.add_argument("--draft-block4-ms", type=float, default=3.2, help="Measured parallel draft time at nmax=3 (ms)")
    ap.add_argument("--draft-block8-ms", type=float, default=4.3, help="Measured parallel draft time at nmax=7 (ms)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = json.load(open(args.post_json))
    fixed = {}
    for r in rows:
        lbl = r.get("label", "")
        if lbl.startswith(args.spec_prefix):
            n = int(lbl.split("=")[1].split()[0])
            w = r["workloads"]
            fixed[n] = {
                "ea": float(np.mean([w[k]["mean_accepted"] for k in ("coding", "reasoning", "tool_call")])),
                "ms": float(np.mean([w[k]["ms_per_step"] for k in ("coding", "reasoning", "tool_call")])),
                "tps": float(np.mean([w[k]["tps"] for k in ("coding", "reasoning", "tool_call")])),
            }

    e_a = {0: 0.0}
    t_step = {0: args.plain_ms}
    for n, d in sorted(fixed.items()):
        e_a[n] = d["ea"]
        t_step[n] = d["ms"]

    # Interpolate missing intermediate integers using concave exponential saturation for E[A(k)]
    # (linear interpolation artificially forces flat S_1=S_2=S_3 and P(A=1)=P(A=2)=0).
    max_n = max(e_a)
    ns_known = sorted(e_a)
    missing_ns = [k for k in range(1, max_n + 1) if k not in e_a]
    if missing_ns:
        # Fit E[A(k)] = A_max * (1 - exp(-beta * k)) on known points k >= 1 via grid search
        ks_fit = np.array([k for k in ns_known if k >= 1], dtype=float)
        ys_fit = np.array([e_a[int(k)] for k in ks_fit], dtype=float)
        best = (1e18, max(ys_fit) * 1.05, 0.5)
        for beta in np.linspace(0.05, 3.0, 600):
            basis = 1.0 - np.exp(-beta * ks_fit)
            a_max = float(np.dot(basis, ys_fit) / max(1e-12, float(np.dot(basis, basis))))
            err = float(np.sum((a_max * basis - ys_fit) ** 2))
            if err < best[0]:
                best = (err, a_max, float(beta))
        _, a_max_fit, beta_fit = best
        # For t_step(k) at k >= 1, never linearly interpolate across the n=0 -> n>=1 drafter launch jump!
        # Anchor t_step(k) from known k >= 1 points (or fallback to plain_ms + draft_block4_ms).
        pos_ns = [x for x in ns_known if x >= 1]
        for k in missing_ns:
            lo = max(x for x in ns_known if x < k)
            hi = min(x for x in ns_known if x > k)
            # Anchor concave E[A(k)] shape between exact known endpoints (lo, hi)
            f_lo = a_max_fit * (1.0 - math.exp(-beta_fit * lo))
            f_hi = a_max_fit * (1.0 - math.exp(-beta_fit * hi))
            f_k = a_max_fit * (1.0 - math.exp(-beta_fit * k))
            w_concave = (f_k - f_lo) / max(1e-12, f_hi - f_lo)
            e_a[k] = e_a[lo] + w_concave * (e_a[hi] - e_a[lo])
            if lo >= 1:
                frac = (k - lo) / (hi - lo)
                t_step[k] = t_step[lo] + frac * (t_step[hi] - t_step[lo])
            else:
                # Extrapolate downward from smallest measured k >= 1 toward plain_ms + draft_block4_ms
                t1_floor = args.plain_ms + args.draft_block4_ms
                t_hi = t_step[pos_ns[0]]
                t_step[k] = t1_floor + ((k - 1) / max(1, pos_ns[0] - 1)) * max(0.0, t_hi - t1_floor)

    # Marginal survival S_k = P(A >= k) = E[A(k)] - E[A(k-1)]
    surv = [max(0.0, e_a[k] - e_a[k - 1]) for k in range(1, max_n + 1)]
    # Enforce non-increasing monotonicity on interpolated segments
    for i in range(1, len(surv)):
        if surv[i] > surv[i - 1]:
            surv[i] = surv[i - 1]
    p_cond = [surv[0]] + [surv[i] / surv[i - 1] if surv[i - 1] > 1e-9 else 0.0 for i in range(1, len(surv))]

    # Run exact Dinkelbach ONLY over measured points (0 + measured fixed n) so interpolated points never fabricate optima
    dink = dinkelbach_fixed_n({k: e_a[k] for k in ns_known}, {k: t_step[k] for k in ns_known})

    # Verify-Confirm Oracle ceiling under fixed parallel draft block (n_block = max_n + 1)
    p_eq = [1.0 - surv[0]] + [max(0.0, surv[k - 1] - surv[k]) for k in range(1, max_n)] + [surv[-1]]
    norm_p = sum(p_eq)
    p_eq = [x / norm_p for x in p_eq]

    # Estimate server target verification time t_ver(B) = t_step(B-1) - t_draft(B)
    # Note: for a fixed-block parallel drafter, if the caller trims verify batch to B = min(A+2, max_n+1),
    # t_ver(B) scales with B while t_draft(max_n+1) is sunk.
    t_draft = {}
    for b in range(2, max_n + 2):
        frac = (b - 4) / max(1.0, (max_n + 1 - 4))
        t_draft[b] = max(0.0, args.draft_block4_ms + frac * (args.draft_block8_ms - args.draft_block4_ms))
    t_ver = {1: args.plain_ms}
    for b in range(2, max_n + 2):
        t_ver[b] = max(args.plain_ms, t_step[b - 1] - t_draft[b])

    # Parallel block drafter: draft(max_n+1) is sunk cost; must verify min(A+2, max_n+1) tokens to confirm
    et_oracle_fixed_draft = sum(p_eq[a] * (args.draft_block8_ms + t_ver[min(a + 2, max_n + 1)]) for a in range(max_n + 1))
    tps_oracle_fixed_draft = 1000.0 * (1.0 + e_a[max_n]) / et_oracle_fixed_draft

    # Variable-draft-cost oracle (e.g., autoregressive drafter where draft cost scales with verified tokens)
    et_oracle_var_draft = sum(p_eq[a] * (t_draft.get(min(a + 2, max_n + 1), 0.0) + t_ver[min(a + 2, max_n + 1)]) for a in range(max_n + 1))
    tps_oracle_var_draft = 1000.0 * (1.0 + e_a[max_n]) / et_oracle_var_draft

    out = {
        "optimality_class": "exact_dinkelbach_and_oracle_bound",
        "measured_fixed_n": fixed,
        "interpolated_n": missing_ns,
        "survival_S_k": [round(x, 4) for x in surv],
        "conditional_p_k": [round(x, 4) for x in p_cond],
        "dinkelbach": dink,
        "oracle_bounds": {
            "parallel_block_verify_confirm_ms": round(et_oracle_fixed_draft, 2),
            "parallel_block_verify_confirm_tps": round(tps_oracle_fixed_draft, 2),
            "gain_vs_fixed_n_star_pct": round(100.0 * (tps_oracle_fixed_draft / dink["optimal_tps"] - 1.0), 2),
            "variable_draft_verify_confirm_tps": round(tps_oracle_var_draft, 2),
        },
    }
    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"=== SPECULATIVE ANALYZER ({args.post_json}) ===")
    print(f"  Dinkelbach exact fixed n* = {dink['n_star']} -> {dink['optimal_tps']:.2f} t/s ({len(dink['iterations'])} iters)")
    print(f"  Survival S_k = P(A>=k)    : {out['survival_S_k']}")
    print(f"  Conditional p_k           : {out['conditional_p_k']}")
    ob = out["oracle_bounds"]
    print(f"  Verify-Confirm Oracle (fixed n_block={max_n+1}): {ob['parallel_block_verify_confirm_tps']:.2f} t/s ({ob['gain_vs_fixed_n_star_pct']:+.2f}% ceiling vs fixed n*={dink['n_star']})")
    print(f"  Verify-Confirm Oracle (variable draft)  : {ob['variable_draft_verify_confirm_tps']:.2f} t/s")


if __name__ == "__main__":
    main()
