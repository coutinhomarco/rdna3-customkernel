#!/usr/bin/env python3
import os
import subprocess
from collections import defaultdict

SCRATCH_DIR = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/profile"

def demangle_batch(syms):
    if not syms:
        return {}
    proc = subprocess.run(["c++filt"], input="\n".join(syms), text=True, capture_output=True)
    out = proc.stdout.splitlines()
    return {s: (out[i] if i < len(out) else s) for i, s in enumerate(syms)}

def classify(d):
    if "Cijk_" in d or "rocblas" in d.lower() or "tensile" in d.lower():
        return "rocBLAS/GEMM (F16/FP32)"
    if "mul_mat_q" in d or "mul_mat_id" in d:
        if "IQ3_S" in d or "TYPE_IQ3_S" in d:
            return "MMQ/MatVec IQ3_S"
        if "Q4_K" in d or "TYPE_Q4_K" in d:
            return "MMQ/MatVec Q4_K"
        if "Q5_K" in d or "TYPE_Q5_K" in d:
            return "MMQ/MatVec Q5_K"
        if "Q6_K" in d or "TYPE_Q6_K" in d:
            return "MMQ/MatVec Q6_K"
        if "Q8_0" in d or "TYPE_Q8_0" in d:
            return "MMQ/MatVec Q8_0"
        if "IQ4_NL" in d or "TYPE_IQ4_NL" in d:
            return "MMQ/MatVec IQ4_NL"
        return "MMQ/MatVec Other"
    if "flash_attn" in d:
        return "FlashAttention"
    if "top_k" in d or "argsort" in d or "lightning_indexer" in d or "kpool" in d or "set_rows" in d or "get_rows" in d:
        return "QSA Indexer / TopK / Rows"
    if "quantize_q8_1" in d:
        return "Quantize Q8_1"
    if "gated_delta" in d or "ssm_conv" in d or "solve_tri" in d or "softplus" in d:
        return "GDN / SSM / Conv"
    if "rms_norm" in d or "norm" in d:
        return "RMSNorm / Norm"
    if "rope" in d:
        return "RoPE"
    if "dsv4_hc" in d or "hc_" in d or "silu" in d or "sigmoid" in d or "swiglu" in d or "geglu" in d:
        return "HC / Activations"
    if "cpy" in d or "dup" in d or "concat" in d or "cont" in d or "fill" in d or "scale" in d or "add" in d or "mul" in d:
        return "Elementwise / Copies / Fill"
    return "Other"

def analyze_file(name):
    path = os.path.join(SCRATCH_DIR, f"{name}.tsv")
    if not os.path.exists(path):
        print(f"MISSING: {path}")
        return None
    raw = defaultdict(lambda: [0.0, 0])
    total_ms = 0.0
    total_calls = 0
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            ms = float(parts[0])
            sym = parts[2]
            raw[sym][0] += ms
            raw[sym][1] += 1
            total_ms += ms
            total_calls += 1

    dmap = demangle_batch(list(raw.keys()))
    fams = defaultdict(lambda: [0.0, 0])
    items = []
    for sym, (ms, cnt) in raw.items():
        d = dmap[sym]
        fam = classify(d)
        fams[fam][0] += ms
        fams[fam][1] += cnt
        items.append((ms, cnt, fam, d))

    print(f"\n==================== {name} ====================")
    print(f"Total GPU kernel time: {total_ms:.2f} ms across {total_calls} launches")
    print("\n-- By Kernel Family --")
    for fam, (ms, cnt) in sorted(fams.items(), key=lambda x: -x[1][0]):
        pct = 100.0 * ms / total_ms if total_ms else 0.0
        print(f"  {fam:28s}: {ms:8.2f} ms ({pct:5.1f}%) | {cnt:6d} calls | {ms*1000/cnt:7.1f} us/call")

    print("\n-- Top 15 Kernels --")
    for ms, cnt, fam, d in sorted(items, reverse=True)[:15]:
        pct = 100.0 * ms / total_ms if total_ms else 0.0
        short_d = d if len(d) <= 105 else d[:102] + "..."
        print(f"  {ms:7.2f} ms ({pct:4.1f}%) | {cnt:5d}x ({ms*1000/cnt:6.1f} us) | {short_d}")

    return fams, total_ms, total_calls

def main():
    res = {}
    for name in ["pp512_d0_q5q4", "pp512_d0_q4q4", "pp512_d16k_q5q4", "pp512_d16k_q4q4", "tg64_d16k_q5q4"]:
        res[name] = analyze_file(name)

if __name__ == "__main__":
    main()
