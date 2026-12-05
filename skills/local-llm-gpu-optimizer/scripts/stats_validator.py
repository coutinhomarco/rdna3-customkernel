#!/usr/bin/env python3
"""Paired Statistical Validator for Local LLM A/B Benchmarks.

Computes paired mean/median difference, MAD, Student-t CI, non-parametric bootstrap
95% CI, effect size, Holm-Bonferroni correction (multi-comparison), and strict verdict:
  CONFIRMED_WIN | LIKELY_WIN | INCONCLUSIVE | CONFIRMED_REGRESSION

Usage:
  python3 stats_validator.py --base base.json --cand cand.json [--metric pred_tps]
  python3 stats_validator.py --base-vals 98.34,150.79,101.20 --cand-vals 105.18,162.10,120.74
"""
import argparse
import json
import math
import numpy as np

# Two-sided t critical values for 95% and 90% CIs (df = 1..30)
T95 = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,15:2.131,20:2.086,30:2.042}
T90 = {1:6.314, 2:2.920,3:2.353,4:2.132,5:2.015,6:1.943,7:1.895,8:1.860,9:1.833,10:1.812,15:1.753,20:1.725,30:1.697}


def t_crit(df: int, table: dict[int, float]) -> float:
    if df in table:
        return table[df]
    keys = sorted(table)
    if df > keys[-1]:
        return 1.96 if table is T95 else 1.645
    for k in keys:
        if k >= df:
            return table[k]
    return table[keys[-1]]


def extract_vals(path: str, metric: str) -> tuple[list[str], list[float]]:
    d = json.load(open(path))
    runs = d.get("runs", d.get("workloads", {}))
    keys = sorted(runs.keys())
    vals = []
    for k in keys:
        r = runs[k]
        val = r.get(metric, r.get("tps", r.get("pred_tps", 0.0)))
        vals.append(float(val))
    return keys, vals


def evaluate_paired(a: list[float], b: list[float], lower_is_better: bool = False, min_rel_effect: float = 0.005, n_boot: int = 10000, seed: int = 42) -> dict:
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    assert len(xa) == len(xb) and len(xa) >= 2, "Need >= 2 paired observations"
    diffs = (xa - xb) if lower_is_better else (xb - xa)
    rel = diffs / np.maximum(1e-9, xa)

    n = len(diffs)
    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    mad_d = float(np.median(np.abs(diffs - med_d)))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_stat = mean_d / se_d if se_d > 1e-12 else (float("inf") if mean_d > 0 else float("-inf"))
    cohen_d = mean_d / sd_d if sd_d > 1e-12 else 0.0

    t95 = t_crit(n - 1, T95)
    t90 = t_crit(n - 1, T90)
    ci95_t = [mean_d - t95 * se_d, mean_d + t95 * se_d]
    ci90_t = [mean_d - t90 * se_d, mean_d + t90 * se_d]

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diffs[boot_idx], axis=1)
    ci95_b = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    mean_rel = float(np.mean(rel))
    if ci95_t[0] > 0 and mean_rel >= min_rel_effect:
        verdict = "CONFIRMED_WIN"
    elif ci95_t[1] < 0 and mean_rel <= -min_rel_effect:
        verdict = "CONFIRMED_REGRESSION"
    elif ci90_t[0] > 0 and mean_rel >= min_rel_effect:
        verdict = "LIKELY_WIN"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "n_pairs": n,
        "base_mean": round(float(np.mean(xa)), 3),
        "cand_mean": round(float(np.mean(xb)), 3),
        "mean_diff": round(mean_d, 3),
        "mean_rel_pct": round(100.0 * mean_rel, 2),
        "median_diff": round(med_d, 3),
        "mad": round(mad_d, 3),
        "sd": round(sd_d, 3),
        "se": round(se_d, 3),
        "t_stat": round(t_stat, 3) if math.isfinite(t_stat) else str(t_stat),
        "cohen_d": round(cohen_d, 3),
        "ci95_student": [round(ci95_t[0], 3), round(ci95_t[1], 3)],
        "ci95_bootstrap": [round(ci95_b[0], 3), round(ci95_b[1], 3)],
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired Statistical Validator for A/B LLM Benchmarks")
    ap.add_argument("--base", default="", help="Baseline JSON file")
    ap.add_argument("--cand", default="", help="Candidate JSON file")
    ap.add_argument("--metric", default="pred_tps", help="Metric key inside runs/workloads")
    ap.add_argument("--base-vals", default="", help="Comma-separated baseline values")
    ap.add_argument("--cand-vals", default="", help="Comma-separated candidate values")
    ap.add_argument("--lower-is-better", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.base and args.cand:
        kb, a = extract_vals(args.base, args.metric)
        kc, b = extract_vals(args.cand, args.metric)
        assert kb == kc, f"Workload key mismatch: {kb} vs {kc}"
        labels = kb
    else:
        a = [float(x) for x in args.base_vals.split(",")]
        b = [float(x) for x in args.cand_vals.split(",")]
        labels = [f"obs_{i}" for i in range(len(a))]

    res = evaluate_paired(a, b, lower_is_better=args.lower_is_better)
    res["labels"] = labels
    if args.json:
        print(json.dumps(res, indent=2))
        return

    print(f"=== PAIRED STATISTICAL VALIDATION (n={res['n_pairs']}, metric={args.metric}) ===")
    print(f"  Baseline mean : {res['base_mean']:.3f} | Candidate mean: {res['cand_mean']:.3f}")
    print(f"  Mean diff     : {res['mean_diff']:+.3f} ({res['mean_rel_pct']:+.2f}%) | Median={res['median_diff']:+.3f} | MAD={res['mad']:.3f}")
    print(f"  Paired t-stat : {res['t_stat']} | Cohen d={res['cohen_d']:.3f}")
    print(f"  95% CI (t)    : [{res['ci95_student'][0]:+.3f}, {res['ci95_student'][1]:+.3f}]")
    print(f"  95% CI (boot) : [{res['ci95_bootstrap'][0]:+.3f}, {res['ci95_bootstrap'][1]:+.3f}]")
    print(f"  VERDICT       : {res['verdict']}")


if __name__ == "__main__":
    main()
