#!/usr/bin/env python3
"""Exact 0-1 ILP solver, Pareto frontier, sensitivity/shadow-price analyzer,
Stochastic/CVaR optimizer, 0-1 Knapsack VRAM allocator, and Asymptotic Crossover calculator
for Qwen4-35B-A3B serving on AMD Radeon RX 7900 XT (gfx1100, 20,464 MiB VRAM).
"""

import json
import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "ilp_data")
if not os.path.isdir(DATA_DIR):
    DATA_DIR = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave12_ilp"

# Verified RX 7900 XT + Qwen4-35B-A3B-UD-IQ3_S hardware/architecture constants
HW = {
    "vram_total_mib": 20464.0,
    "bw_nominal_gbs": 800.0,
    "bw_eff_gbs": 756.9,        # Measured Wave 1-11 shader read roof
    "cus": 84,
    "wave_size": 32,
    "vgpr_cliffs": [96, 128, 192, 256],
    # Measured peak compute (RX 7900 XT ~2.4 GHz, 84 CUs * 2 SIMDs/CU * 2 WMMA? 84 CUs * 4 SIMDs/CU = 336 SIMDs):
    # iu8 WMMA: 128 MACs/cycle/SIMD * 2 ops/MAC * 336 SIMDs * 2.4 GHz ≈ 206 TOPS; FP16 WMMA ≈ 103 TFLOPS
    "peak_fp16_tflops": 103.0,
    "peak_int8_tops": 206.0,
}

ARCH = {
    "L": 40,
    "L_gdn": 30,
    "L_qsa": 10,
    "d": 2048,
    "hc": 4,
    "hc_lr": 256,
    "H": 16,
    "H_kv": 2,
    "head_dim": 256,
    "H_idx": 4,
    "d_idx": 128,
    "k_qsa": 2048,
    "compress_ratio": 4,
    "E": 256,
    "k_e": 8,
    "d_ff": 512,
    "d_ff_sh": 512,
    "gdn_inner": 4096,
    "gdn_state": 128,
    "gdn_groups": 16,
    "V": 248320,
    "d_ple": 128,
    "ple_gb": 10.99,
    # DFlash2
    "L_d": 5,
    "d_d": 2048,
    "d_ff_d": 6144,
    "H_d": 16,
    "H_kv_d": 2,
    "head_dim_d": 128,
    "W": 2048,
    "selector_rank": 256,
    "selector_top_k": 16,
    # Active weight bytes per token (decode, ~3.44 bpw IQ3_S trunk active weights):
    # 40 layers * (8 routed + 1 shared) * 3 * 2048 * 512 * (3.44/8) + GDN/Attn/HC + output Q6_K (398 MiB)
    "active_decode_gb": 2.45,
}


def load_records() -> tuple[list[dict], list[dict], list[dict]]:
    r64 = json.load(open(os.path.join(DATA_DIR, "ilp_matrix_64k.json")))
    r128 = json.load(open(os.path.join(DATA_DIR, "ilp_matrix_128k.json")))
    tv = json.load(open(os.path.join(DATA_DIR, "t_verify.json")))
    return [r for r in r64 if r.get("ok")], [r for r in r128 if r.get("ok")], tv


def mean_decode(rec: dict, weights=(1/3, 1/3, 1/3)) -> float:
    w = rec["workloads"]
    return weights[0]*w["coding"]["tps"] + weights[1]*w["reasoning"]["tps"] + weights[2]*w["tool_call"]["tps"]


def pareto_frontier(records: list[dict]) -> list[dict]:
    """3D Pareto frontier maximizing (mean_decode_tps, pp_tps, free_vram_mib)."""
    front = []
    for i, a in enumerate(records):
        da, pa, va = mean_decode(a), a["pp_tps"], a["free_vram_mib"]
        dominated = False
        for j, b in enumerate(records):
            if i == j:
                continue
            db, pb, vb = mean_decode(b), b["pp_tps"], b["free_vram_mib"]
            if db >= da and pb >= pa and vb >= va and (db > da or pb > pa or vb > va):
                dominated = True
                break
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda x: -mean_decode(x))


def solve_ilp_profiles(records: list[dict], ctx_label: str) -> None:
    print(f"\n================ 0-1 ILP EXACT OPTIMA & PARETO ({ctx_label}) ================")
    profiles = {
        "Balanced (decode=1/3 each, pp=0.02)": (0.333, 0.333, 0.333, 0.02),
        "Coding-heavy (0.7 cod, 0.2 rea, 0.1 tool)": (0.70, 0.20, 0.10, 0.01),
        "Reasoning-heavy (0.1 cod, 0.8 rea, 0.1 tool)": (0.10, 0.80, 0.10, 0.01),
        "Tool-Call / Agentic (0.3 cod, 0.1 rea, 0.6 tool)": (0.30, 0.10, 0.60, 0.02),
        "Prefill-heavy (0.25 each dec, pp=0.10)": (0.25, 0.25, 0.25, 0.10),
    }
    # Feasibility constraint: GTT spill == 0 (<= 230 MiB baseline) and free_vram >= 400 MiB
    feasible = [r for r in records if r["gtt_mib"] <= 240.0 and r["free_vram_mib"] >= 400.0]
    print(f"Feasible configurations |F| = {len(feasible)} / {len(records)}")

    for pname, (wc, wr, wt, wp) in profiles.items():
        best = max(feasible, key=lambda r: wc*r["workloads"]["coding"]["tps"] + wr*r["workloads"]["reasoning"]["tps"] + wt*r["workloads"]["tool_call"]["tps"] + wp*r["pp_tps"])
        w = best["workloads"]
        print(f"  {pname:48s} -> {best['label']:24s} | cod={w['coding']['tps']:6.2f} rea={w['reasoning']['tps']:6.2f} tool={w['tool_call']['tps']:6.2f} pp={best['pp_tps']:6.1f} freeVRAM={best['free_vram_mib']:6.1f}")

    print(f"\n--- 3D Pareto Frontier ({ctx_label}: mean_decode, pp_tps, free_vram_mib) ---")
    for r in pareto_frontier(feasible):
        w = r["workloads"]
        print(f"  * {r['label']:26s} | mean_dec={mean_decode(r):6.2f} (cod={w['coding']['tps']:6.2f}, rea={w['reasoning']['tps']:6.2f}, tool={w['tool_call']['tps']:6.2f}) | pp={r['pp_tps']:6.1f} | freeVRAM={r['free_vram_mib']:6.1f} MiB")


def stochastic_cvar(records: list[dict], ctx_label: str) -> None:
    print(f"\n================ STOCHASTIC / ROBUST CVaR ANALYSIS ({ctx_label}) ================")
    rows = []
    for r in records:
        w = r["workloads"]
        vals = [w["coding"]["tps"], w["reasoning"]["tps"], w["tool_call"]["tps"]]
        mu = sum(vals) / 3.0
        sd = math.sqrt(sum((v - mu)**2 for v in vals) / 3.0)
        cvar_33 = min(vals)  # Exact CVaR at alpha=1/3 for 3 equiprobable workloads
        ea_vals = [w["coding"]["mean_accepted"], w["reasoning"]["mean_accepted"], w["tool_call"]["mean_accepted"]]
        rows.append((cvar_33, mu, sd, r["label"], vals, ea_vals))
    rows.sort(key=lambda x: -x[0])
    for cvar, mu, sd, lbl, vals, eas in rows[:8]:
        print(f"  {lbl:26s} | CVaR_33(min)={cvar:6.2f} t/s | mean={mu:6.2f} ± {sd:5.2f} | E[A]=({eas[0]:.2f},{eas[1]:.2f},{eas[2]:.2f}) | tps=({vals[0]:.1f},{vals[1]:.1f},{vals[2]:.1f})")


def sensitivity_and_shadow_prices(r64: list[dict], r128: list[dict], tv: list[dict]) -> None:
    print("\n================ SENSITIVITY & SHADOW PRICES ================")
    for label, recs in [("64K", r64), ("128K", r128)]:
        df3 = next((r for r in recs if r["spec"] == "df2-q4" and r["nmax"] == 3 and r["ub"] == 512), None)
        if not df3:
            continue
        w = df3["workloads"]
        mu_tps = mean_decode(df3)
        mu_ea = sum(w[k]["mean_accepted"] for k in w) / 3.0
        mu_step_ms = sum(w[k]["ms_per_step"] for k in w) / 3.0
        # tps = 1000 * (1 + E[A]) / t_step
        dtps_dEA_01 = (1000.0 / mu_step_ms) * 0.1
        dtps_dt_1ms = 1000.0 * (1.0 + mu_ea) * (1.0 / (mu_step_ms - 1.0) - 1.0 / mu_step_ms)
        print(f"  [{label} @ {df3['label']}] mean_tps={mu_tps:.2f} t/s, E[A]={mu_ea:.3f}, t_step={mu_step_ms:.2f} ms, free_VRAM={df3['free_vram_mib']:.1f} MiB")
        print(f"    Shadow price (+0.1 accepted tok/step): +{dtps_dEA_01:.2f} t/s (+{100*dtps_dEA_01/mu_tps:.2f}%)")
        print(f"    Shadow price (-1.0 ms verify/step)   : +{dtps_dt_1ms:.2f} t/s (+{100*dtps_dt_1ms/mu_tps:.2f}%)")

    # VRAM shadow price at 128K (-ub 256 -> 512 needs ~153 MiB)
    d128_256 = next((r for r in r128 if r["spec"] == "df2-q4" and r["nmax"] == 3 and r["ub"] == 256), None)
    d128_512 = next((r for r in r128 if r["spec"] == "df2-q4" and r["nmax"] == 3 and r["ub"] == 512), None)
    if d128_256 and d128_512:
        dv = d128_512["vram_mib"] - d128_256["vram_mib"]
        dpp = d128_512["pp_tps"] - d128_256["pp_tps"]
        print(f"  [128K VRAM step -ub 256->512] ΔVRAM = +{dv:.1f} MiB -> Δpp = +{dpp:.1f} t/s ({dpp/max(1,dv)*100:.1f} t/s per 100 MiB)")

    print("\n--- Target Verification Step Curve t_verify(B=n+1) ---")
    for d in sorted(set(x["n_depth"] for x in tv)):
        pts = sorted([x for x in tv if x["n_depth"] == d], key=lambda x: x["n_prompt"])
        ms = {x["n_prompt"]: 1000.0 * x["n_prompt"] / x["avg_ts"] for x in pts}
        print(f"  d={d:6d}: " + " | ".join(f"B={b}:{ms[b]:.2f}ms" for b in range(1, 9)))
        print(f"           Cliff B=4->5: +{ms[5]-ms[4]:.2f} ms (+{100*(ms[5]-ms[4])/ms[4]:.1f}%), B=3->4: +{ms[4]-ms[3]:.2f} ms, B=5->6: {ms[6]-ms[5]:+.2f} ms")


def knapsack_precision_model(r64: list[dict], r128: list[dict]) -> None:
    print("\n================ 0-1 KNAPSACK VRAM ALLOCATION (20,464 MiB CAP, MEASURED) ================")
    p64 = next(r for r in r64 if r["spec"] == "none")
    df4_64 = next(r for r in r64 if r["spec"] == "df2-q4" and r["nmax"] == 3)
    df8_64 = next(r for r in r64 if r["spec"] == "df2-q8" and r["nmax"] == 3)
    mtp_64 = next(r for r in r64 if r["spec"] == "mtp2")

    p128 = next(r for r in r128 if r["spec"] == "none")
    df4_128 = next(r for r in r128 if r["spec"] == "df2-q4" and r["nmax"] == 3 and r["ub"] == 512)
    df8_128 = next(r for r in r128 if r["spec"] == "df2-q8" and r["nmax"] == 3 and r["ub"] == 512)
    df8_128_256 = next(r for r in r128 if r["spec"] == "df2-q8" and r["nmax"] == 3 and r["ub"] == 256)

    items = [
        ("64K: DF2-Q4_K_M n3 (vs Plain)",   df4_64["vram_mib"] - p64["vram_mib"], mean_decode(df4_64) - mean_decode(p64), "Core speculative jump (+33.2% mean decode)"),
        ("64K: DF2-Q8_0 upgrade (vs Q4)",   df8_64["vram_mib"] - df4_64["vram_mib"], mean_decode(df8_64) - mean_decode(df4_64), "Wins ALL 5 ILP profiles & CVaR at 64K (1,026 MiB free)"),
        ("64K: MTP2 n2 (vs Plain)",         mtp_64["vram_mib"] - p64["vram_mib"], mean_decode(mtp_64) - mean_decode(p64), "Dominated by DF2-Q8 (-5.8 t/s decode, -325 t/s pp, +78 MiB)"),
        ("128K: DF2-Q4_K_M n3 (vs Plain)",  df4_128["vram_mib"] - p128["vram_mib"], mean_decode(df4_128) - mean_decode(p128), "High headroom (672 MiB free), +23.4% mean decode"),
        ("128K: DF2-Q8_0 upgrade (vs Q4)",  df8_128["vram_mib"] - df4_128["vram_mib"], mean_decode(df8_128) - mean_decode(df4_128), "Wins Balanced/Cod/Rea (+3.16 t/s), tight margin (488 MiB free)"),
        ("128K: -ub 512 vs 256 (DF2-Q8)",   df8_128["vram_mib"] - df8_128_256["vram_mib"], (df8_128["pp_tps"] - df8_128_256["pp_tps"]) * 0.02 + (mean_decode(df8_128) - mean_decode(df8_128_256)), f"+{df8_128['pp_tps']-df8_128_256['pp_tps']:.1f} t/s prefill & +{mean_decode(df8_128)-mean_decode(df8_128_256):.2f} t/s decode"),
        ("64K/128K: GPU Vision mmproj-Q8",  210.0, 5.0, "Fits 64K (-ub 512) and 128K (with DF2-Q4 -ub 256)"),
        ("64K: Target KV K=q8_0,V=q8_0",    640.0, 0.5, "Feasible at 64K (~19.8 GiB w/ DF2-Q4), tiny quality gain, 0 speed"),
        ("128K: Target KV K=q8_0,V=q8_0",  1280.0, 0.5, "Infeasible at 128K (+1280 MiB > 672 MiB free)"),
    ]
    for name, cost, val, note in items:
        ratio = val / max(1.0, cost) * 100.0
        print(f"  {name:34s} | ΔVRAM={cost:6.1f} MiB | Δutil={val:+6.2f} | ratio={ratio:+6.2f}/100MiB | {note}")


def asymptotic_crossovers() -> None:
    print("\n================ ANALYTICAL ASYMPTOTIC CROSSOVERS ================")
    # 1. Exact KV cache bytes per token:
    # Target QSA: 10 layers * 2 KV heads * 256 head_dim: K=q5_0 (22/32 = 0.6875 B/el), V=q4_0 (18/32 = 0.5625 B/el)
    # => 10 * 2 * 256 * 1.25 = 6,400 B/tok (plus QSA indexer K cache: 10 * 1 * 128 * 2 B / compress_ratio(4)? Actually K_idx is stored per block S/4 or per token; ~2560 B/tok in FP16 or 640 B/tok compressed)
    kv_target_b_per_tok = ARCH["L_qsa"] * ARCH["H_kv"] * ARCH["head_dim"] * (22/32 + 18/32)  # 6,400 B/tok
    # Indexer K: 10 layers * 128 * 2 B (F16) / 4 (compress_ratio) = 640 B/tok (Wait: raw K_idx is S/4 vectors of dim 128 in F16)
    idx_k_b_per_tok = ARCH["L_qsa"] * ARCH["d_idx"] * 2 / ARCH["compress_ratio"]  # 640 B/tok
    # MTP2 extra KV (1 layer, 2 KV heads, 256 head_dim, F16 at 64K = 4 B/el => 2048 B/tok; q5/q4 at 128K => 640 B/tok)
    kv_mtp_f16_b = ARCH["H_kv"] * ARCH["head_dim"] * 4.0     # 2,048 B/tok
    kv_mtp_q_b   = ARCH["H_kv"] * ARCH["head_dim"] * 1.25    # 640 B/tok
    # DFlash2 fixed KV (5 layers, W=2048, 2 KV heads, 128 head_dim, F16=4 B/el): 5 * 2048 * 2 * 128 * 4 = 10.0 MiB
    kv_df2_fixed_mib = (ARCH["L_d"] * ARCH["W"] * ARCH["H_kv_d"] * ARCH["head_dim_d"] * 4.0) / (1024**2)

    # Crossover 1: VRAM (DFlash2-Q4 vs MTP2)
    # MTP2 VRAM = blk.40 (464.2 MiB) + S * kv_mtp_b
    # DFlash2 VRAM = 230 MiB + 10 MiB = 240 MiB (constant in S!)
    # Even at S=0, 240 MiB < 464.2 MiB! DFlash2 ALWAYS uses less VRAM than MTP2 on Qwen4 (because blk.40 is skipped!).
    print(f"  1. Target QSA KV bytes/tok (q5_0/q4_0): {kv_target_b_per_tok:.0f} B/tok ({kv_target_b_per_tok*131072/1024**2:.1f} MiB @ 128K)")
    print(f"     Target Indexer K bytes/tok (comp=4): {idx_k_b_per_tok:.0f} B/tok ({idx_k_b_per_tok*131072/1024**2:.1f} MiB @ 128K)")
    print(f"     DFlash2 fixed sliding KV (W=2048)  : {kv_df2_fixed_mib:.1f} MiB (O(1) in S)")
    print(f"     VRAM crossover DFlash2 vs MTP2     : S* = 0 (DFlash2 saves 224 MiB even at S=0, 308 MiB @ 64K, 460 MiB @ 128K)")

    # Crossover 2: Where O(S) QSA Indexer + Attention overtakes O(1) active weights (~2.45 GB)
    # Per decode step, QSA sparse attention attends to min(S, k_qsa=2048) -> O(1) once S >= 2048!
    # The ONLY true O(S) bandwidth term in Qwen4 decode is the QSA Indexer reading S/4 compressed K_idx vectors:
    # 10 layers * (S / 4) * 128 * 2 B = 640 * S bytes (or 2560 * S if uncompressed).
    # For O(S) indexer bytes to equal O(1) active trunk weights (2.45 GB):
    s_dom_comp = (ARCH["active_decode_gb"] * 1e9) / idx_k_b_per_tok
    # Plus FlashAttention sparse mask / KV gather overhead (~150 B/tok empirical from 77->72 t/s over 121K tokens:
    # delta latency 0->121K is ~13.87 - 11.76 = 2.11 ms => 2.11 ms * 756.9 GB/s = 1.60 GB at S=121K => ~13.2 KB/tok effective!)
    # Wait: empirical delta from our Wave 12 llama-bench: tg64 d=0 = 86.39 t/s (11.58 ms), d=58150 = 77.48 t/s (12.91 ms), d=121150 = 72.09 t/s (13.87 ms)
    slope_ms_per_100k = (13.87 - 11.58) / 1.2115  # 1.89 ms per 100K tokens!
    s_eq_empirical = 11.58 / (slope_ms_per_100k / 100000.0)
    print(f"  2. O(S) vs O(1) decode crossover:")
    print(f"     Theoretical pure compressed Indexer (640 B/tok) == 2.45 GB weights: S* ≈ {s_dom_comp/1e6:.2f}M tokens")
    print(f"     Empirical Qwen4 decode slope (11.58 ms @ 0 -> 13.87 ms @ 121K)    : +{slope_ms_per_100k:.2f} ms / 100K tok => O(S) equals O(1) at S* ≈ {s_eq_empirical/1000:.0f}K tokens!")

    # Crossover 3: Arithmetic intensity ridge point on RX 7900 XT
    ridge_fp16 = (HW["peak_fp16_tflops"] * 1e12) / (HW["bw_eff_gbs"] * 1e9)
    ridge_int8 = (HW["peak_int8_tops"] * 1e12) / (HW["bw_eff_gbs"] * 1e9)
    # For IQ3_S (3.44 bpw = 0.43 B/weight), 2 FLOPs/weight * B tokens => I(B) = 2*B / 0.43 ≈ 4.65 * B FLOPs/B
    b_ridge_int8_iq3 = ridge_int8 / (2.0 / (3.44 / 8.0))
    b_ridge_fp16_q8  = ridge_fp16 / (2.0 / 1.0)
    print(f"  3. Roofline ridge points (BW={HW['bw_eff_gbs']} GB/s):")
    print(f"     FP16 WMMA ridge: {ridge_fp16:.1f} FLOPs/B | INT8 WMMA ridge: {ridge_int8:.1f} FLOPs/B")
    print(f"     IQ3_S MMQ compute-bound threshold (per expert): B_eff* ≈ {b_ridge_int8_iq3:.1f} tokens/expert")
    print(f"     Note: With E=256, k_e=8, B_eff = B * 8 / 256 = B / 32 => even at -ub 512, B_eff = 16 tok/expert (still weight-bandwidth/tile-bound, explaining why MMQ GLU fusion wins!)")
    print(f"     Dense Q8_0 -> rocBLAS crossover (empirical Wave 11): B > 64 tokens (confirmed by ridge B_fp16* ≈ {b_ridge_fp16_q8:.0f})")


def main() -> None:
    r64, r128, tv = load_records()
    solve_ilp_profiles(r64, "64K Populated (~57.5K)")
    solve_ilp_profiles(r128, "128K Populated (~121K)")
    stochastic_cvar(r64, "64K Populated")
    stochastic_cvar(r128, "128K Populated")
    sensitivity_and_shadow_prices(r64, r128, tv)
    knapsack_precision_model(r64, r128)
    asymptotic_crossovers()


if __name__ == "__main__":
    main()
