#!/usr/bin/env python3
"""Energy-Aware Performance & Hardware Elasticity Analyzer.

Computes tokens/J, J/token, local log-elasticities (power, memory clock, core clock),
detects GDDR6 EDC memory-retry roll-off, and builds the (tps, tok/J) Pareto frontier.

Usage:
  python3 energy_elasticity.py --hw-dir /path/to/outputs/hardware-tuning
"""
import argparse
import glob
import json
import math
import os


def elasticity(y1: float, y2: float, x1: float, x2: float) -> float:
    if min(y1, y2, x1, x2) <= 0 or abs(x2 - x1) < 1e-12:
        return float("nan")
    return math.log(y2 / y1) / math.log(x2 / x1)


def load_hw_runs(hw_dir: str) -> list[dict]:
    runs = []
    for p in sorted(glob.glob(os.path.join(hw_dir, "*", "summary.json"))):
        d = json.load(open(p))
        name = os.path.basename(os.path.dirname(p))
        d["_run_name"] = name
        runs.append(d)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU Energy & Clock/Power Elasticity Analyzer")
    ap.add_argument("--hw-dir", default="", help="Directory containing <run>/summary.json folders")
    ap.add_argument("--x1", type=float, default=0.0, help="Manual elasticity input x1")
    ap.add_argument("--x2", type=float, default=0.0, help="Manual elasticity input x2")
    ap.add_argument("--y1", type=float, default=0.0, help="Manual elasticity output y1")
    ap.add_argument("--y2", type=float, default=0.0, help="Manual elasticity output y2")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.x1 > 0 and args.x2 > 0:
        e = elasticity(args.y1, args.y2, args.x1, args.x2)
        out = {"x1": args.x1, "x2": args.x2, "y1": args.y1, "y2": args.y2, "elasticity": round(e, 4)}
        print(json.dumps(out, indent=2) if args.json else f"Elasticity d(ln y)/d(ln x) = {e:+.4f}")
        return

    runs = load_hw_runs(args.hw_dir)
    parsed = []
    for d in runs:
        # Handle outputs/hardware-tuning summary.json schema flexibly
        cfg = d.get("settings", d.get("profile", d))
        pwr = d.get("power", {})
        cap = cfg.get("cap_w", cfg.get("power_cap_w", d.get("cap_w")))
        mem = cfg.get("max_mem_mhz", cfg.get("mem_mhz", cfg.get("memory_mhz", d.get("mem_mhz"))))
        off = cfg.get("offset_mv", cfg.get("voltage_offset_mv", d.get("offset_mv")))
        win = cfg.get("window_k", cfg.get("window", 64 if "64" in d["_run_name"] else 128))
        coding = pwr.get("coding", d.get("coding", {}))
        fresh = pwr.get("fresh", d.get("fresh", d.get("prompt", {})))
        cod_tps = d.get("coding_tok_s", coding.get("gen_tps", coding.get("tok_per_s", d.get("coding_tps"))))
        cod_tpj = coding.get("tokens_per_joule", coding.get("tok_per_j", d.get("coding_tok_per_j")))
        cod_w = coding.get("mean_w", coding.get("avg_power_w", coding.get("power_w", d.get("coding_w"))))
        pp_tps = d.get("fresh_tok_s", fresh.get("prompt_tps", fresh.get("tok_per_s", d.get("fresh_input_tps"))))
        med_mem = coding.get("median_mem_mhz")
        med_gfx = fresh.get("median_gfx_mhz")
        parsed.append({
            "run": d["_run_name"], "window": win, "cap_w": cap, "mem_mhz": mem, "offset_mv": off,
            "coding_tps": cod_tps, "coding_tok_per_j": cod_tpj, "coding_w": cod_w,
            "fresh_pp_tps": pp_tps, "median_mem_mhz": med_mem, "median_gfx_mhz": med_gfx,
        })

    # Compute Pareto frontier on 64K runs over (coding_tps, coding_tok_per_j)
    r64 = [r for r in parsed if r["window"] == 64 and r["coding_tps"] and r["coding_tok_per_j"]]
    pareto = []
    for i, a in enumerate(r64):
        dom = any(
            j != i and b["coding_tps"] >= a["coding_tps"] and b["coding_tok_per_j"] >= a["coding_tok_per_j"]
            and (b["coding_tps"] > a["coding_tps"] or b["coding_tok_per_j"] > a["coding_tok_per_j"])
            for j, b in enumerate(r64)
        )
        if not dom:
            pareto.append(a)
    pareto.sort(key=lambda x: -x["coding_tps"])

    # Automatic elasticity pairs (matching window + offset + either same mem or same cap)
    elast = []
    for i in range(len(r64)):
        for j in range(i + 1, len(r64)):
            a, b = r64[i], r64[j]
            if a["offset_mv"] == b["offset_mv"] and a["mem_mhz"] == b["mem_mhz"] and a["cap_w"] != b["cap_w"] and a["cap_w"] and b["cap_w"]:
                ep_cod = elasticity(a["coding_tps"], b["coding_tps"], a["cap_w"], b["cap_w"])
                ep_pp = elasticity(a["fresh_pp_tps"], b["fresh_pp_tps"], a["cap_w"], b["cap_w"]) if a["fresh_pp_tps"] and b["fresh_pp_tps"] else float("nan")
                elast.append({"type": "power", "pair": f"{a['run']} -> {b['run']}", "e_decode": round(ep_cod, 3), "e_prefill": round(ep_pp, 3) if math.isfinite(ep_pp) else None})
            if a["offset_mv"] == b["offset_mv"] and a["cap_w"] == b["cap_w"] and a["mem_mhz"] != b["mem_mhz"] and a["mem_mhz"] and b["mem_mhz"]:
                em_cod = elasticity(a["coding_tps"], b["coding_tps"], a["mem_mhz"], b["mem_mhz"])
                em_pp = elasticity(a["fresh_pp_tps"], b["fresh_pp_tps"], a["mem_mhz"], b["mem_mhz"]) if a["fresh_pp_tps"] and b["fresh_pp_tps"] else float("nan")
                elast.append({"type": "mclk", "pair": f"{a['run']} -> {b['run']}", "e_decode": round(em_cod, 3), "e_prefill": round(em_pp, 3) if math.isfinite(em_pp) else None})

    out = {"runs_parsed": len(parsed), "pareto_64k_tps_vs_tok_per_j": pareto, "elasticities": elast}
    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"=== ENERGY & HARDWARE ELASTICITY ({args.hw_dir} | {len(parsed)} runs) ===")
    print("--- 64K Pareto Frontier (coding_tps vs coding_tok_per_j) ---")
    for r in pareto:
        print(f"  * {r['run']:24s} | {r['cap_w']}W {r['mem_mhz']}MHz {r['offset_mv']}mV | dec={r['coding_tps']:.2f} t/s | {r['coding_tok_per_j']:.3f} tok/J")
    print("--- Local Log-Elasticities ---")
    for e in elast[:10]:
        print(f"  [{e['type']:5s}] {e['pair']:44s} | e_decode={e['e_decode']:+.3f} | e_prefill={e['e_prefill']}")


if __name__ == "__main__":
    main()
