#!/usr/bin/env python3
"""Run Final Cumulative Wave 16 Verification Matrix + W16_4F HCC Trace + Full VGPR Audit."""
import json, os, shutil, sys

W16_DIR = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave16"
OUT_DIR = os.path.join(W16_DIR, "final_matrix")
sys.path.insert(0, W16_DIR)
import w16_verify as v

ALL_FLAGS = [
    "GGML_RDNA3_FUSE_DRAFT_Q8",
    "GGML_RDNA3_FUSE_DRAFT_TAIL",
    "GGML_RDNA3_GDN_MMQ_NORM",
    "GGML_RDNA3_GDN_FUSE_CONV_PREP",
    "GGML_RDNA3_MOE_FUSE_Q8",
    "GGML_RDNA3_FUSE_SHARED_EXPERT",
    "GGML_RDNA3_FUSE_HC_PRE_MLP",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP",
    "GGML_RDNA3_FUSE_INDEXER_TOPK",
    "GGML_RDNA3_KV_PAD_STRIDE_FIX",
]

def flags_up_to(enabled):
    s = set(enabled)
    return {k: ("1" if k in s else "0") for k in ALL_FLAGS}

CONFIGS = [
    ("W15_3D_on", flags_up_to([])),
    ("W16_4A",    flags_up_to(ALL_FLAGS[:2])),
    ("W16_4B",    flags_up_to(ALL_FLAGS[:4])),
    ("W16_4C",    flags_up_to(ALL_FLAGS[:6])),
    ("W16_4D",    flags_up_to(ALL_FLAGS[:7])),
    ("W16_4E",    flags_up_to(ALL_FLAGS[:9])),
    ("W16_4F",    flags_up_to(ALL_FLAGS[:10])),
]

os.makedirs(OUT_DIR, exist_ok=True)

# 1. Full VGPR / LDS / Spill Audit for all Wave 16 kernels
vgpr_pat = (
    r"rdna3_dflash2_conv_k2_q8|rdna3_dflash2_post_topk|rdna3_gdn_|"
    r"rdna3_moe_swiglu_q8|rdna3_shared_expert|rdna3_hc_down_scale_silu|"
    r"rdna3_hc_up_pre_q6_K|rdna3_hc_post_rms_norm|rdna3_shgate_hc_post|"
    r"rdna3_qsa_pack_zero|rdna3_qsa_kpool_mean|lightning_indexer_kernel_qsa_rows|"
    r"rdna3_indexer_topk_mask"
)
vgpr_hits = v.audit_vgpr(vgpr_pat)
with open(os.path.join(OUT_DIR, "vgpr_audit.json"), "w") as f:
    json.dump(vgpr_hits, f, indent=2)

# 2. Final Tier-1 HCC Trace with all Wave 16 flags ON (W16_4F)
hcc_res = v.run_hcc_trace(os.path.join(OUT_DIR, "hcc_trace"), flags_up_to(ALL_FLAGS))
with open(os.path.join(OUT_DIR, "hcc_summary.json"), "w") as f:
    json.dump(hcc_res, f, indent=2)

print("\n=== Top-25 Kernels by GPU Time (W16_4F, per steady-state cycle) ===")
top_k = sorted(hcc_res["by_k"].items(), key=lambda x: -x[1][1])
for i, (k, (cnt, ms)) in enumerate(top_k[:25], 1):
    avg_us = (ms * 1000.0 / cnt) if cnt > 0 else 0.0
    print(f"  {i:2d}. {k:42s} {cnt:6.1f}/cyc | {ms:6.3f} ms | {avg_us:6.2f} us/call")

# 3. Full 7-row Cumulative Tier-2 Unprofiled Benchmark Matrix
ab_res = v.run_ab(OUT_DIR, CONFIGS)

# 4. Copy final W16_4F trace log to wave16_spec_timing_trace.log
w16_trace = ab_res["W16_4F"]["trace_path"]
dst_trace = os.path.join(W16_DIR, "wave16_spec_timing_trace.log")
shutil.copy2(w16_trace, dst_trace)
print(f"\nCopied final trace to {dst_trace}")
