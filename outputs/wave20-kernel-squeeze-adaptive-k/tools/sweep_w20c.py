#!/usr/bin/env python3
"""WS-20C Adaptive-K calibration + multi-B graph reuse audit at 0K (5 workloads)."""
import json, os, subprocess, sys, time

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

BENCH = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0/bench_p0.py"
DFLASH_V3 = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v3.gguf"
OUT = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave20/sweep_w20c"
os.makedirs(OUT, exist_ok=True)

W18_FLAGS = [
    "GGML_RDNA3_DFLASH2_VOCAB_TRIM=98304",
    "GGML_RDNA3_FAST_TOPK=1", "GGML_RDNA3_FUSE_SWIGLU_Q8=1", "GGML_RDNA3_FUSE_DRAFT_Q8=1",
    "GGML_RDNA3_FUSE_DRAFT_TAIL=1", "GGML_RDNA3_GDN_MMQ_NORM=1", "GGML_RDNA3_GDN_FUSE_CONV_PREP=1",
    "GGML_RDNA3_MOE_FUSE_Q8=1", "GGML_RDNA3_FUSE_SHARED_EXPERT=1", "GGML_RDNA3_FUSE_HC_PRE_MLP=1",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1", "GGML_RDNA3_FUSE_INDEXER_TOPK=1", "GGML_RDNA3_KV_PAD_STRIDE_FIX=1",
    "GGML_RDNA3_DFLASH2_ATTN_MIX_TAP=1", "GGML_RDNA3_BATCH_COPY=1", "GGML_RDNA3_MAPPED_H2D=0",
    "GGML_RDNA3_FUSE_DRAFT_CONV_NORM=1", "GGML_RDNA3_FUSE_MOE_ROUTER_TOPK=1", "GGML_RDNA3_FUSE_MOE_RED_SHGATE=1",
    "GGML_RDNA3_QSA_FILL_TKM_DEFER=1", "GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS=1", "GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS=1",
    "GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0=1", "GGML_RDNA3_PERSISTENT_KPOOL_META=1", "GGML_RDNA3_SPARSE_TOPK_COMPACT=1",
    "GGML_RDNA3_SPARSE_FA_GQA8=1",
]

CFGS = [
    ("ak_m2_t10", 5, ["GGML_RDNA3_ADAPTIVE_K=1", "GGML_RDNA3_ADAPTIVE_K_MIN=2", "GGML_RDNA3_ADAPTIVE_K_TEMP=1.0"]),
    ("ak_m2_t15", 5, ["GGML_RDNA3_ADAPTIVE_K=1", "GGML_RDNA3_ADAPTIVE_K_MIN=2", "GGML_RDNA3_ADAPTIVE_K_TEMP=1.5"]),
    ("ak_m2_t20", 5, ["GGML_RDNA3_ADAPTIVE_K=1", "GGML_RDNA3_ADAPTIVE_K_MIN=2", "GGML_RDNA3_ADAPTIVE_K_TEMP=2.0"]),
    ("ak_m3_t15", 5, ["GGML_RDNA3_ADAPTIVE_K=1", "GGML_RDNA3_ADAPTIVE_K_MIN=3", "GGML_RDNA3_ADAPTIVE_K_TEMP=1.5"]),
    ("ak_m3_t20", 5, ["GGML_RDNA3_ADAPTIVE_K=1", "GGML_RDNA3_ADAPTIVE_K_MIN=3", "GGML_RDNA3_ADAPTIVE_K_TEMP=2.0"]),
]

for label, n_max, extra in CFGS:
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p):
        os.remove(trace_p)
    cmd = [
        sys.executable, BENCH,
        "--label", label, "--ctx", "65536", "--depth-tokens", "0", "--ub", "512",
        "--spec-type", "draft-dflash2", "--dflash", DFLASH_V3, "--n-max", str(n_max),
        "--suite", "extended", "--n-predict", "256", "--port", "8124",
        "--out-json", out_j, "--env", f"SPEC_TIMING_FILE={trace_p}",
    ]
    for kv in W18_FLAGS + extra:
        cmd += ["--env", kv]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    d = json.load(open(out_j))
    tr = pb.parse_trace(trace_p) if os.path.exists(trace_p) else {}
    m = tr.get("metrics_med_p95", {})
    gs = tr.get("graph_stats", {})
    step = m.get("step_total_ms", {}).get("med", 0.0)
    tgt = m.get("t_target_gpu_ms", {}).get("med", 0.0)
    dft = m.get("t_draft_fwd_gpu_ms", {}).get("med", 0.0)
    tb = m.get("t_target_build_ms", {}).get("med", 0.0)
    upd = gs.get("TGT", {}).get("graph_upd", -1)
    eager = tr.get("eager_total", -1)
    r = d["runs"]
    parts = " | ".join(f"{nm}={v['pred_tps']:.1f}(AL={1+v['mean_accepted']:.2f},d={v['draft_n']/v['steps']:.2f})" for nm, v in r.items())
    print(f"{label:11s} core={d['core_avg_tps']:6.2f} all={d['all_avg_tps']:6.2f} step={step:5.2f} tgt={tgt:5.2f} dft={dft:4.2f} bld={tb:4.2f} upd={upd:3d} eager={eager} | {parts}", flush=True)
