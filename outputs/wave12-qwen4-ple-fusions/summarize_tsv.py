#!/usr/bin/env python3
"""Summarize a single libhip_trace.so TSV file (<ms>\t<src>\t<symbol>) with c++filt."""
import subprocess
import sys
from collections import defaultdict

def classify(name):
    if "mul_mat_q" in name or "mul_mat_vec_q" in name: return "MMQ / MatVecQ"
    if "Cijk_" in name or "rocblas" in name.lower(): return "rocBLAS / GEMM"
    if "flash_attn" in name: return "FlashAttention"
    if "gated_delta_net" in name or "ssm" in name or "conv" in name: return "GDN / SSM / Conv"
    if "dsv4_hc" in name or "silu" in name or "sigmoid" in name: return "HC / Activations"
    if "rms_norm" in name: return "RMSNorm"
    if "topk_moe" in name or "indexer" in name or "get_rows" in name: return "QSA Indexer / TopK / Rows"
    if "rope" in name: return "RoPE"
    if "quantize_q8_1" in name: return "Quantize Q8_1"
    if any(x in name for x in ("convert_unary", "cpy_", "k_bin", "unary_op", "set_rows", "sum_rows", "soft_max", "scale", "fill", "dequantize_block")):
        return "Elementwise / Copies / Dequant"
    return "Other"

def demangle(names):
    if not names: return []
    p = subprocess.run(["c++filt"] + names, capture_output=True, text=True)
    return p.stdout.splitlines()

def summarize(path, label):
    by_k = defaultdict(lambda: [0, 0.0])
    by_fam = defaultdict(lambda: [0, 0.0])
    tot_ms = 0.0
    tot_calls = 0
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3: continue
            dur_ms = float(parts[0])
            kname = parts[2]
            by_k[kname][0] += 1
            by_k[kname][1] += dur_ms
            fam = classify(kname)
            by_fam[fam][0] += 1
            by_fam[fam][1] += dur_ms
            tot_ms += dur_ms
            tot_calls += 1
    print(f"\n=== {label} (total={tot_ms:.2f} ms, calls={tot_calls}) ===")
    for fam, (c, m) in sorted(by_fam.items(), key=lambda x: -x[1][1]):
        print(f"  {fam:30s}: {m:8.2f} ms ({100*m/max(1e-9,tot_ms):5.1f}%) | {c:6d} calls")
    top = sorted(by_k.items(), key=lambda x: -x[1][1])[:15]
    dm = demangle([k for k, _ in top])
    print("  -- Top 15 Kernels --")
    for (k, (c, m)), dname in zip(top, dm):
        print(f"  {m:8.2f} ms ({100*m/max(1e-9,tot_ms):5.1f}%) | {c:5d}x | {dname[:95]}")

if __name__ == "__main__":
    summarize(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
