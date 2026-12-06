#!/usr/bin/env python3
"""Wave 18 Long-Context Knee Attribution Analyzer (Pass 1 + Cuts A & B on Pass 2 HCC traces)."""
import argparse, json, os, re, statistics, sys
from collections import defaultdict

def parse_unprof_details(log_path):
    """Extract per-step inp_us, pre_graph_us, comp_us, gpu_ms from steady-state TGT nt=4 reused=1 steps."""
    lines = open(log_path).readlines()
    last_pref = 0
    for i, l in enumerate(lines):
        m = re.search(r"SRV_TGT_BEG .* n=(\d+)", l)
        if m and int(m.group(1)) > 8:
            last_pref = i
    inps, pres, comps, gpus, applys = [], [], [], [], []
    cur_ub = None
    for l in lines[last_pref:]:
        m = re.search(r"UBATCH role=TGT nt=4 reused=1 t0=(\d+) apply_us=([\d.]+) build_us=([\d.]+) inp_us=([\d.]+) comp_us=([\d.]+)", l)
        if m:
            cur_ub = (int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
            applys.append(cur_ub[1])
            inps.append(cur_ub[3])
            comps.append(cur_ub[4])
        m2 = re.search(r"GPU_GRAPH .* t0=(\d+) t1=(\d+) gpu_ms=([\d.]+) nodes=6876 graph=1 upd=0", l)
        if m2 and cur_ub:
            pre = (int(m2.group(1)) - cur_ub[0]) * 1e-3 - (cur_ub[1] + cur_ub[2] + cur_ub[3])
            pres.append(pre)
            gpus.append(float(m2.group(3)))
            cur_ub = None
    return {
        "n_steady": len(gpus),
        "apply_med_us": round(statistics.median(applys), 1) if applys else 0.0,
        "inp_med_us": round(statistics.median(inps), 1) if inps else 0.0,
        "pre_graph_med_us": round(statistics.median(pres), 1) if pres else 0.0,
        "pre_graph_min_us": round(min(pres), 1) if pres else 0.0,
        "comp_med_us": round(statistics.median(comps), 1) if comps else 0.0,
        "gpu_med_ms": round(statistics.median(gpus), 3) if gpus else 0.0,
    }

def analyze_pass1(pass1_dir):
    print("=" * 115)
    print("PASS 1: UNPROFILED 5-POINT CONTEXT LADDER")
    print("=" * 115)
    rows = []
    for p in ["P0", "P1", "P2", "P3", "P4"]:
        sp = os.path.join(pass1_dir, f"unprof_{p}", "summary.json")
        if not os.path.exists(sp):
            continue
        d = json.load(open(sp))
        det = parse_unprof_details(os.path.join(pass1_dir, f"unprof_{p}", "spec_timing.log"))
        m = d["trace"]["metrics_med_p95"]
        gs = d["trace"]["graph_stats"]["TGT"]
        eff_d = d["cache_n"] + d["prompt_n"]
        tgt = m["t_target_gpu_ms"]["med"]
        kv  = m["t_draft_kv_gpu_ms"]["med"]
        fwd = m["t_draft_fwd_gpu_ms"]["med"]
        tot = m["step_total_ms"]["med"]
        p95 = m["step_total_ms"]["p95"]
        host = tot - (tgt + kv + fwd)
        tel = d["telemetry"]
        rows.append({
            "p": p, "cache_n": d["cache_n"], "prompt_n": d["prompt_n"], "eff_d": eff_d,
            "tot": tot, "p95": p95, "tgt": tgt, "kv": kv, "fwd": fwd, "host": host,
            "inp_us": det["inp_med_us"], "pre_us": det["pre_graph_med_us"],
            "tps": d["pred_tps"], "al": d["tok_per_step"],
            "ghit": gs["graph_hit"], "gtot": gs["total"], "gupd": gs["graph_upd"], "geag": gs["eager"],
            "vram": d["vram_mib"], "gtt": d["gtt_mib"],
            "sclk": tel.get("median_sclk_mhz"), "mclk": tel.get("median_mclk_mhz"), "pwr": tel.get("mean_power_w"),
        })
        print(f"{p} eff_d={eff_d:7d} (cache={d['cache_n']:6d}+pp={d['prompt_n']:3d}) | "
              f"step={tot:6.3f}/{p95:6.3f}ms tgt={tgt:6.3f} kv={kv:5.3f} fwd={fwd:5.3f} host={host:5.3f}ms "
              f"(inp={det['inp_med_us']:5.1f}us pre={det['pre_graph_med_us']:5.1f}us) | "
              f"{d['pred_tps']:6.2f}t/s AL={d['tok_per_step']:.2f} | G={gs['graph_hit']}/{gs['total']} u={gs['graph_upd']} e={gs['eager']} | "
              f"V={d['vram_mib']:.0f} GTT={d['gtt_mib']:.0f} | SCLK={tel.get('median_sclk_mhz')} P={tel.get('mean_power_w')}W")
    print("\n--- INTERVAL DELTAS & SLOPES ---")
    for a, b in zip(rows, rows[1:]):
        dd_k = (b["eff_d"] - a["eff_d"]) / 1000.0
        dtot = (b["tot"] - a["tot"]) * 1000.0
        dtgt = (b["tgt"] - a["tgt"]) * 1000.0
        ddft = ((b["kv"] + b["fwd"]) - (a["kv"] + a["fwd"])) * 1000.0
        dhst = (b["host"] - a["host"]) * 1000.0
        dinp = b["inp_us"] - a["inp_us"]
        dpre = b["pre_us"] - a["pre_us"]
        print(f"  {a['p']}->{b['p']} (dD={dd_k:6.2f}K): "
              f"dStep={dtot:+7.1f}us ({dtot/dd_k:+6.2f} us/1K) | "
              f"dTGT_gpu={dtgt:+7.1f}us ({dtgt/dd_k:+6.2f} us/1K) | "
              f"dDFT_gpu={ddft:+6.1f}us | "
              f"dHost={dhst:+6.1f}us (dInp={dinp:+5.1f}us, dPre={dpre:+5.1f}us)")
    return rows

def norm_kname(raw, queue, tgt_q, dft_qs):
    """Normalize kernel name while preserving key structural distinctions."""
    n = raw
    # Strip trailing :corr_id:tid already done by parser
    if n.startswith("Cijk_"):
        n = "rocblas_Cijk_gemm"
    # Distinguish draft vs target for shared generic names
    role = "TGT" if queue == tgt_q else ("DFT" if queue in dft_qs else f"Q{queue}")
    return role, n

def parse_hcc(hcc_path):
    """Parse HCC ops trace into list of (beg_ns, end_ns, queue, name)."""
    ops = []
    with open(hcc_path) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            parts = line.split(" ", 2)
            if len(parts) < 3:
                continue
            ts = parts[0].split(":")
            if len(ts) != 2:
                continue
            try:
                beg = int(ts[0])
                end = int(ts[1])
            except ValueError:
                continue
            q = parts[1]
            # Strip trailing :corr_id:tid
            rest = parts[2]
            c2 = rest.rfind(":")
            c1 = rest.rfind(":", 0, c2) if c2 > 0 else -1
            name = rest[:c1] if c1 > 0 else rest
            ops.append((beg, end, q, name))
    return ops

def extract_cycles(ops):
    """Segment HCC trace into steady-state Verify+Draft cycles bounded by TGT argmax_f32_final."""
    # Find TGT queue (contains rdna3_mul_mat_vec_q_moe_glu_q8)
    q_counts = defaultdict(int)
    for _, _, q, name in ops:
        if "rdna3_mul_mat_vec_q_moe_glu_q8" in name:
            q_counts[q] += 1
    tgt_q = max(q_counts, key=q_counts.get)
    # Find all TGT argmax_f32_final indices
    argmax_idxs = [i for i, (_, _, q, name) in enumerate(ops) if q == tgt_q and "argmax_f32_final" in name]
    # Also identify DFT queues: queues that run mul_mat_vec_q or flash_attn_ext != tgt_q
    dft_qs = set()
    for _, _, q, name in ops:
        if q != tgt_q and ("rdna3_dflash2" in name or "mul_mat_vec_q" in name or "flash_attn_ext" in name):
            dft_qs.add(q)

    # A complete Verify+Draft cycle spans from right after argmax[k] (which includes DFT_KV + DFT_FWD + next TGT Verify ending at argmax[k+1])
    # Wait: even cleaner, let's check both [Verify k -> Draft k] AND [Draft k-1 -> Verify k].
    # Between argmax[k] and argmax[k+1], we have:
    #   D2H logits (1:1 or 1:0), DFT_KV (1:2), DFT_FWD (1:3), H2D staged (1:0/1:1), TGT Verify (1:1 ending at argmax[k+1])
    # Check kernel count in each interval to isolate steady-state nt=4 Verify+Draft cycles!
    cycles = []
    for k in range(len(argmax_idxs) - 1):
        i0 = argmax_idxs[k] + 1
        i1 = argmax_idxs[k + 1]
        sub = ops[i0 : i1 + 1]
        n_tgt = sum(1 for _, _, q, _ in sub if q == tgt_q)
        n_dft = sum(1 for _, _, q, _ in sub if q in dft_qs)
        n_moe = sum(1 for _, _, q, nm in sub if q == tgt_q and "rdna3_mul_mat_vec_q_moe_glu_q8" in nm)
        # Steady Verify+Draft has 40 MoE GLU calls, ~850-950 TGT kernels, ~120-200 DFT kernels, and NO prefill (>1200 ops or rocblas_Cijk_gemm)
        has_cijk = any(nm.startswith("Cijk_") for _, _, q, nm in sub if q == tgt_q)
        if n_moe == 40 and n_dft >= 80 and not has_cijk:
            wall_ms = (sub[-1][1] - sub[0][0]) * 1e-6
            act_tgt_us = sum((e - b) for b, e, q, _ in sub if q == tgt_q) * 1e-3
            act_dft_us = sum((e - b) for b, e, q, _ in sub if q in dft_qs) * 1e-3
            moe_us = sum((e - b) for b, e, q, nm in sub if q == tgt_q and "rdna3_mul_mat_vec_q_moe_glu_q8" in nm) * 1e-3
            max_gap_tgt_us = 0.0
            prev_e = None
            in_tgt = False
            for b, e, q, nm in sub:
                if q == tgt_q:
                    if "rdna3_batched_d2d_copy" in nm or "k_get_rows" in nm:
                        in_tgt = True
                    if in_tgt:
                        if prev_e is not None and b > prev_e:
                            g = (b - prev_e) * 1e-3
                            if g > max_gap_tgt_us:
                                max_gap_tgt_us = g
                        prev_e = e
            cycles.append({
                "idx": k, "i0": i0, "i1": i1, "ops": sub,
                "n_ops": len(sub), "n_tgt": n_tgt, "n_dft": n_dft,
                "wall_ms": wall_ms, "act_tgt_us": act_tgt_us, "act_dft_us": act_dft_us,
                "act_tot_us": act_tgt_us + act_dft_us, "moe_us": moe_us, "max_gap_tgt_us": max_gap_tgt_us,
            })
    return tgt_q, dft_qs, cycles

def classify_subsystem(role, name):
    if role == "DFT":
        return "3. Draft dflash2"
    # Target model (role == TGT or Q1:0)
    if any(k in name for k in ["flash_attn", "fattn", "k_get_rows_f16", "convert_"]):
        # wait: check convert/dequant vs attention
        if "flash_attn" in name or "fattn" in name or "cpy_f32_f16" in name:
            return "1. QSA Attention"
    if any(k in name for k in ["lightning_indexer", "indexer_topk", "top_k_mask", "kpool", "get_rows_f16", "get_rows_f32", "k_get_rows", "k_set_rows", "qsa", "fwht", "rope_fwht", "k_concat", "k_fill", "k_scale", "add_f32", "rms_norm_mul_rope"]):
        # Careful: k_get_rows / rms_norm_mul_rope / k_set_rows are used in QSA indexer/KV AND embedding
        if any(x in name for x in ["lightning_indexer", "indexer_topk", "top_k_mask", "k_concat", "k_fill"]):
            return "2. QSA Indexer & Sparse Sel"
        if any(x in name for x in ["qsa", "fwht"]):
            return "1. QSA Attention"
    if any(k in name for k in ["gated_delta_net", "gdn", "ssm_conv", "l2_norm"]):
        return "4. GDN (30 layers)"
    if any(k in name for k in ["moe", "hc_", "mul_mat_q", "mul_mat_vec_q", "quantize_q8", "argmax", "rms_norm", "batched_d2d", "Copy", "Fill"]):
        return "5. Context-Invariant (MoE/HC/Misc)"
    return "5. Context-Invariant (MoE/HC/Misc)"

def agg_cycle(cyc, tgt_q, dft_qs):
    by_k = defaultdict(lambda: [0, 0.0]) # [cnt, sum_us]
    for b, e, q, nm in cyc["ops"]:
        role, kn = norm_kname(nm, q, tgt_q, dft_qs)
        # Skip raw CopyDeviceToHost/HostToDevice on 1:0? Keep them tagged by role so nothing is hidden!
        key = f"{role}:{kn}"
        by_k[key][0] += 1
        by_k[key][1] += (e - b) * 1e-3
    return by_k

def analyze_pass2(hcc_dir, points):
    print("\n" + "=" * 115)
    print("PASS 2: ROCTRACER HCC KERNEL ATTRIBUTION (CUTS A & B)")
    print("=" * 115)
    selected = {}
    agg_med = {}
    for p in points:
        pdir = os.path.join(hcc_dir, f"hcc_{p}")
        sp = os.path.join(pdir, "summary.json")
        if not os.path.exists(sp):
            print(f"  [SKIP] {p}: no summary.json")
            continue
        d = json.load(open(sp))
        hcc_file = d["hcc_file"]
        ops = parse_hcc(hcc_file)
        tgt_q, dft_qs, cycles = extract_cycles(ops)
        print(f"\n[{p}] cache={d['cache_n']} prompt={d['prompt_n']} eff_d={d['cache_n']+d['prompt_n']} | "
              f"tgt_q={tgt_q} dft_qs={sorted(dft_qs)} | total_ops={len(ops)} | steady_cycles={len(cycles)}")
        # Only use cycles from the SECOND request (measurement request = last ~8 cycles)
        # Identify measurement cycles: after the largest time gap between consecutive cycles (request boundary)
        if len(cycles) > 3:
            gaps = [(cycles[i+1]["ops"][0][0] - cycles[i]["ops"][-1][1]) * 1e-6 for i in range(len(cycles)-1)]
            max_g = max(gaps)
            if max_g > 30.0: # >30ms between warmup and measurement request
                split_i = gaps.index(max_g) + 1
                meas_cycles = cycles[split_i:]
                print(f"  Split warmup ({split_i} cyc) vs measurement ({len(meas_cycles)} cyc) at gap={max_g:.1f}ms")
            else:
                meas_cycles = cycles[2:]
        else:
            meas_cycles = cycles
        for c in meas_cycles:
            print(f"    cyc#{c['idx']:2d}: ops={c['n_ops']:4d} (tgt={c['n_tgt']:3d}, dft={c['n_dft']:3d}) | "
                  f"wall={c['wall_ms']:6.3f}ms | act_tgt={c['act_tgt_us']:8.1f}us act_dft={c['act_dft_us']:6.1f}us "
                  f"moe_glu={c['moe_us']:6.1f}us | max_tgt_gap={c['max_gap_tgt_us']:6.1f}us")
        # Pick the clean cycle closest to median act_tot_us with low max_gap_tgt_us (< 250us)
        clean = [c for c in meas_cycles if c["max_gap_tgt_us"] < 250.0] or meas_cycles
        med_act = statistics.median(c["act_tot_us"] for c in clean)
        best = min(clean, key=lambda c: abs(c["act_tot_us"] - med_act))
        print(f"  -> Selected clean cycle #{best['idx']} (act_tot={best['act_tot_us']:.1f}us, median={med_act:.1f}us, n_clean={len(clean)})")
        selected[p] = (best, agg_cycle(best, tgt_q, dft_qs), tgt_q, dft_qs, d)
        # Also compute per-kernel median across all clean cycles for robustness check
        all_aggs = [agg_cycle(c, tgt_q, dft_qs) for c in clean]
        all_keys = set().union(*[a.keys() for a in all_aggs])
        med_k = {}
        for k in all_keys:
            cnts = [a[k][0] if k in a else 0 for a in all_aggs]
            vals = [a[k][1] if k in a else 0.0 for a in all_aggs]
            med_k[k] = [int(statistics.median(cnts)), statistics.median(vals)]
        agg_med[p] = med_k

    # Compare using selected clean cycle (and verify vs median)
    avail = [p for p in points if p in selected]
    if len(avail) < 2:
        return

    all_keys = sorted(set().union(*[selected[p][1].keys() for p in avail]))

    # Refine subsystem classification specifically for QSA gather_pooled (k_get_rows) and QSA set_rows / flash_attn
    def subsys_refined(key):
        role, nm = key.split(":", 1)
        if role == "DFT":
            return "3. Draft dflash2"
        if role.startswith("Q"):
            return "5. Context-Invariant (Copies/Misc)"
        if any(x in nm for x in ["flash_attn", "fattn", "rdna3_k_rope_fwht", "rdna3_v_fwht64"]):
            return "1. QSA Attention"
        if any(x in nm for x in ["lightning_indexer", "indexer_topk", "top_k_mask", "k_get_rows", "k_concat", "k_fill", "k_set_rows", "k_scale", "add_f32", "rms_norm_mul_rope"]):
            # Wait: check if k_get_rows scales with context! If it scales by >20us P0->P3, it's QSA gather_pooled!
            return "2. QSA Indexer & Sparse Sel"
        if any(x in nm for x in ["gated_delta_net", "gdn", "ssm_conv", "l2_norm"]):
            return "4. GDN (30 layers)"
        return "5. Context-Invariant (MoE/HC/Misc)"

    # Print full kernel table sorted by |P3 - P0| (or last - first)
    p_first, p_last = avail[0], avail[-1]
    print("\n" + "=" * 115)
    print(f"CUT A — TOP DELTA KERNELS (Active GPU us = sum(EndNs-BeginNs), {p_first} -> {p_last})")
    print("=" * 115)
    hdr = f"{'Kernel':48s} | " + " | ".join(f"{p:>13s}" for p in avail)
    if "P0" in selected and "P1" in selected and "P2" in selected and "P3" in selected:
        hdr += " |   d(0->1)   d(1->2)   d(2->3)   d(0->3)"
    print(hdr)
    print("-" * len(hdr))

    ranked = []
    for k in all_keys:
        vals = {p: selected[p][1].get(k, [0, 0.0]) for p in avail}
        delta = vals[p_last][1] - vals[p_first][1]
        ranked.append((abs(delta), delta, k, vals))
    ranked.sort(reverse=True)

    for _, delta, k, vals in ranked[:30]:
        if abs(delta) < 5.0 and max(v[1] for v in vals.values()) < 50.0:
            continue
        cols = " | ".join(f"{vals[p][0]:3d}x {vals[p][1]:7.1f}" for p in avail)
        extra = ""
        if all(x in selected for x in ("P0", "P1", "P2", "P3")):
            d01 = vals["P1"][1] - vals["P0"][1]
            d12 = vals["P2"][1] - vals["P1"][1]
            d23 = vals["P3"][1] - vals["P2"][1]
            d03 = vals["P3"][1] - vals["P0"][1]
            extra = f" | {d01:+9.1f} {d12:+9.1f} {d23:+9.1f} {d03:+9.1f}"
        print(f"{k[:48]:48s} | {cols}{extra}")

    # Totals row
    print("-" * len(hdr))
    tot_cols = " | ".join(f"{sum(v[0] for v in selected[p][1].values()):3d}x {sum(v[1] for v in selected[p][1].values()):7.1f}" for p in avail)
    extra = ""
    if all(x in selected for x in ("P0", "P1", "P2", "P3")):
        t = {p: sum(v[1] for v in selected[p][1].values()) for p in avail}
        extra = f" | {t['P1']-t['P0']:+9.1f} {t['P2']-t['P1']:+9.1f} {t['P3']-t['P2']:+9.1f} {t['P3']-t['P0']:+9.1f}"
    print(f"{'TOTAL ALL ACTIVE GPU OPS (us)':48s} | {tot_cols}{extra}")

    # Subsystem breakdown
    print("\n" + "=" * 115)
    print("CUT A — SUBSYSTEM ATTRIBUTION (Active GPU us)")
    print("=" * 115)
    sub_tot = defaultdict(lambda: defaultdict(float))
    sub_cnt = defaultdict(lambda: defaultdict(int))
    for k in all_keys:
        s = subsys_refined(k)
        for p in avail:
            c, u = selected[p][1].get(k, [0, 0.0])
            sub_tot[s][p] += u
            sub_cnt[s][p] += c
    for s in sorted(sub_tot.keys()):
        cols = " | ".join(f"{sub_cnt[s][p]:3d}x {sub_tot[s][p]:7.1f}" for p in avail)
        extra = ""
        if all(x in selected for x in ("P0", "P1", "P2", "P3")):
            d01 = sub_tot[s]["P1"] - sub_tot[s]["P0"]
            d12 = sub_tot[s]["P2"] - sub_tot[s]["P1"]
            d23 = sub_tot[s]["P3"] - sub_tot[s]["P2"]
            d03 = sub_tot[s]["P3"] - sub_tot[s]["P0"]
            extra = f" | {d01:+9.1f} {d12:+9.1f} {d23:+9.1f} {d03:+9.1f}"
        print(f"{s:48s} | {cols}{extra}")

    # Cut B: Infinity Cache Eviction Audit
    print("\n" + "=" * 115)
    print("CUT B — INFINITY CACHE EVICTION AUDIT (Context-Invariant TGT Kernels: Single-Cycle & Median-of-Clean)")
    print("=" * 115)
    cutb_targets = [
        ("TGT:rdna3_mul_mat_vec_q_moe_glu_q8", "MoE gate+up (IQ3_S, 40L)"),
        ("TGT:mul_mat_vec_q_moe", "MoE down (IQ3_S, 40L)"),
        ("TGT:rdna3_hc_up_pre_q6_K", "HC up+pre (Q6_K, 80 calls)"),
        ("TGT:rdna3_hc_down_scale_silu_q8_0", "HC down+scale+silu (Q8_0)"),
        ("TGT:mul_mat_q_few_wmma", "Dense projections WMMA"),
        ("TGT:mul_mat_vec_q", "TGT MMVQ (LM head + shared/dense)"),
    ]
    for k, desc in cutb_targets:
        parts = []
        base_u = agg_med[avail[0]].get(k, [0, 0.0])[1]
        for p in avail:
            c, u = agg_med[p].get(k, [0, 0.0])
            pct = ((u - base_u) / base_u * 100.0) if base_u > 0 else 0.0
            parts.append(f"{p}:{u:7.1f}us ({pct:+5.2f}%)")
        print(f"  {desc:36s} [{k[4:]:32s}] | " + " | ".join(parts))

    # Dump JSON for report generation
    out_json = os.path.join(hcc_dir, "cut_ab_results.json")
    save = {
        "selected": {p: {"cycle_idx": selected[p][0]["idx"], "act_tgt_us": selected[p][0]["act_tgt_us"],
                         "act_dft_us": selected[p][0]["act_dft_us"], "by_kernel": selected[p][1]} for p in avail},
        "median": agg_med,
    }
    json.dump(save, open(out_json, "w"), indent=2)
    print(f"\nSaved detailed Cut A/B JSON to {out_json}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1-dir", default="")
    ap.add_argument("--hcc-dir", default="")
    ap.add_argument("--points", default="P0,P1,P2,P3")
    args = ap.parse_args()
    if args.pass1_dir:
        analyze_pass1(args.pass1_dir)
    if args.hcc_dir:
        analyze_pass2(args.hcc_dir, args.points.split(","))
