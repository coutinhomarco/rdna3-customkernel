#!/usr/bin/env python3
"""Hierarchical Roofline, Operational Red-Blue Pebble I/O Bounds, Little's Law MLP,
and MoE Unique-Expert Reuse Analyzer.

Usage:
  python3 roofline_io_bounds.py --profile templates/hardware-model-profile.json \
      --measured-b1-ms 11.05 --measured-spec-ms 17.50 [--trace /tmp/trace.tsv]
"""
import argparse
import collections
import json
import math


def moe_reuse_table(e_total: int, k_active: int, batches: list[int]) -> list[dict]:
    rows = []
    for b in batches:
        eu = e_total * (1.0 - (1.0 - k_active / e_total) ** b)
        reuse = (b * k_active) / eu if eu > 0 else 1.0
        rows.append({
            "B": b,
            "E_unique_uniform": round(eu, 2),
            "pct_experts": round(100.0 * eu / e_total, 1),
            "ideal_reuse_uniform": round(reuse, 2),
            "B_eff": round(b * k_active / e_total, 3),
        })
    return rows


def analyze_trace(path: str, top_k: int = 12) -> dict:
    cnt = collections.Counter()
    dur = collections.Counter()
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                try:
                    ms = float(p[0])
                except ValueError:
                    continue
                cnt[p[2]] += 1
                dur[p[2]] += ms
    tot_ms = sum(dur.values())
    tot_n = sum(cnt.values())
    top = [
        {"symbol": k, "ms": round(v, 2), "pct": round(100.0 * v / max(1e-9, tot_ms), 2), "calls": cnt[k]}
        for k, v in dur.most_common(top_k)
    ]
    return {"total_launches": tot_n, "total_ms": round(tot_ms, 2), "top_kernels": top}


def main() -> None:
    ap = argparse.ArgumentParser(description="Hierarchical Roofline & I/O Lower-Bound Analyzer")
    ap.add_argument("--profile", required=True, help="Path to hardware-model-profile.json")
    ap.add_argument("--measured-b1-ms", type=float, default=0.0, help="Measured B=1 decode step time (ms)")
    ap.add_argument("--measured-spec-ms", type=float, default=0.0, help="Measured speculative step time (ms)")
    ap.add_argument("--depth", type=int, default=0, help="Populated context depth S (tokens)")
    ap.add_argument("--occ-waves", type=int, default=12, help="Target waves/warps per SIMD/SM for Little's Law")
    ap.add_argument("--trace", default="", help="Optional libhip_trace.so TSV path")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    prof = json.load(open(args.profile))
    hw = prof["hardware"]
    md = prof["model"]

    bw_eff = hw["bw_eff_gbs"] * 1e9  # B/s
    mem_lat = hw.get("mem_latency_ns", 250.0) * 1e-9
    n_simds = hw["cu_or_sm_count"] * hw.get("simds_per_cu", 4)

    # Ridge points
    ridge_fp16 = (hw["peak_fp16_mma_tflops"] * 1e12) / bw_eff
    ridge_int8 = (hw["peak_int8_mma_tops"] * 1e12) / bw_eff
    ridge_valu = (hw.get("peak_fp32_valu_tflops", hw["peak_fp16_mma_tflops"] * 0.5) * 1e12) / bw_eff

    # Little's Law MLP
    inflight_bytes = bw_eff * mem_lat
    active_waves = n_simds * args.occ_waves
    bytes_per_wave = inflight_bytes / max(1, active_waves)

    # Operational Red-Blue Pebble compulsory I/O bounds
    s = max(0, args.depth)
    kv_topk = min(s, md.get("sparse_attn_topk", s))
    kv_compulsory_gb = (kv_topk * md.get("kv_bytes_per_tok", 0) + s * md.get("indexer_k_bytes_per_tok", 0)) / 1e9

    b1_bytes_gb = md["active_gpu_weights_b1_gb"] + kv_compulsory_gb
    b1_floor_ms = (b1_bytes_gb * 1e9 / bw_eff) * 1000.0

    dft_gb = md.get("drafter", {}).get("active_step_gb", 0.0)
    spec_bytes_gb = md.get("active_gpu_weights_b4_gb", md["active_gpu_weights_b1_gb"]) + dft_gb + kv_compulsory_gb
    spec_floor_ms = (spec_bytes_gb * 1e9 / bw_eff) * 1000.0

    out = {
        "optimality_class": "hardware_lower_bound",
        "device": hw["gpu_name"],
        "model": md["name"],
        "depth_S": s,
        "roofline_ridge_flops_per_byte": {
            "fp16_mma": round(ridge_fp16, 1),
            "int8_mma": round(ridge_int8, 1),
            "fp32_valu": round(ridge_valu, 1),
        },
        "littles_law_mlp": {
            "bw_eff_gbs": hw["bw_eff_gbs"],
            "mem_latency_ns": hw.get("mem_latency_ns", 250.0),
            "required_inflight_kib": round(inflight_bytes / 1024.0, 1),
            "active_waves": active_waves,
            "required_bytes_per_wave": round(bytes_per_wave, 1),
        },
        "pebble_io_bounds": {
            "compulsory_kv_indexer_gb": round(kv_compulsory_gb, 4),
            "b1_compulsory_gb": round(b1_bytes_gb, 4),
            "b1_io_lower_bound_ms": round(b1_floor_ms, 3),
            "b1_max_tps": round(1000.0 / b1_floor_ms, 1),
            "spec_compulsory_gb": round(spec_bytes_gb, 4),
            "spec_io_lower_bound_ms": round(spec_floor_ms, 3),
        },
        "moe_reuse_uniform": moe_reuse_table(
            md.get("moe_experts_total", 1),
            md.get("moe_experts_active", 1),
            [1, 2, 4, 5, 8, 16, 64, 512],
        ) if md.get("moe_experts_total", 1) > 1 else [],
    }

    if args.measured_b1_ms > 0:
        out["pebble_io_bounds"]["b1_measured_ms"] = args.measured_b1_ms
        out["pebble_io_bounds"]["b1_time_efficiency_pct"] = round(100.0 * b1_floor_ms / args.measured_b1_ms, 2)
        out["pebble_io_bounds"]["b1_remaining_speedup_ceiling"] = round(args.measured_b1_ms / b1_floor_ms, 2)
    if args.measured_spec_ms > 0:
        out["pebble_io_bounds"]["spec_measured_ms"] = args.measured_spec_ms
        out["pebble_io_bounds"]["spec_time_efficiency_pct"] = round(100.0 * spec_floor_ms / args.measured_spec_ms, 2)
        out["pebble_io_bounds"]["spec_remaining_speedup_ceiling"] = round(args.measured_spec_ms / spec_floor_ms, 2)

    if args.trace:
        out["trace_summary"] = analyze_trace(args.trace)

    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"=== HIERARCHICAL ROOFLINE & I/O BOUNDS ({hw['gpu_name']} | {md['name']} | S={s}) ===")
    r = out["roofline_ridge_flops_per_byte"]
    print(f"  Ridge points (FLOPs/B): FP16 MMA={r['fp16_mma']} | INT8 MMA={r['int8_mma']} | FP32 VALU={r['fp32_valu']}")
    m = out["littles_law_mlp"]
    print(f"  Little's Law MLP      : {m['required_inflight_kib']} KiB in-flight ({m['required_bytes_per_wave']} B/wave @ {m['active_waves']} waves)")
    p = out["pebble_io_bounds"]
    print(f"  B=1 compulsory I/O    : {p['b1_compulsory_gb']:.3f} GB -> floor {p['b1_io_lower_bound_ms']:.2f} ms ({p['b1_max_tps']:.1f} t/s)"
          + (f" | measured {args.measured_b1_ms:.2f} ms (eff={p['b1_time_efficiency_pct']:.1f}%, ceiling={p['b1_remaining_speedup_ceiling']:.2f}x)" if args.measured_b1_ms > 0 else ""))
    print(f"  Spec compulsory I/O   : {p['spec_compulsory_gb']:.3f} GB -> floor {p['spec_io_lower_bound_ms']:.2f} ms"
          + (f" | measured {args.measured_spec_ms:.2f} ms (eff={p['spec_time_efficiency_pct']:.1f}%, ceiling={p['spec_remaining_speedup_ceiling']:.2f}x)" if args.measured_spec_ms > 0 else ""))
    if out["moe_reuse_uniform"]:
        print("  MoE uniform reuse (verify with real routing trace before grouping!):")
        for row in out["moe_reuse_uniform"]:
            print(f"    B={row['B']:3d}: E[U]={row['E_unique_uniform']:6.2f} ({row['pct_experts']:5.1f}%), reuse={row['ideal_reuse_uniform']:.2f}x, B_eff={row['B_eff']:.2f}")


if __name__ == "__main__":
    main()
