#!/usr/bin/env python3
"""Verify text quality & token-level parity across spec=none, K=3, K=4(on/off), K=5(on)."""
import json, os, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0")
import bench_p0 as bp

SERVER = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-server"
MODEL = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
DFLASH_V3 = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v3.gguf"

W18_ENV = {
    "GGML_RDNA3_Q8_SMALL_K": "2", "GGML_RDNA3_FUSE_MMVQ_SCALE": "0",
    "GGML_RDNA3_FUSE_SHGATE": "1", "GGML_RDNA3_FUSE_SHGATE_FULL": "1",
    "GGML_RDNA3_ROCBLAS_TUNE": "1", "GGML_RDNA3_QSA_ROWS": "1",
    "GGML_RDNA3_FUSE_MMQ_GLU": "1", "GGML_RDNA3_MMVQ_MMID_MAX": "8",
    "GGML_RDNA3_MULTI_GRAPH": "1", "GGML_RDNA3_DFLASH2_SKIP_ANCHOR": "1",
    "GGML_RDNA3_FUSE_DFLASH2_CONV": "1", "GGML_RDNA3_MMVQ_B4_WIDE": "1",
    "GGML_RDNA3_FUSE_FILL_REPEAT": "1", "GGML_RDNA3_DFLASH2_VOCAB_TRIM": "98304",
    "GGML_CUDA_GRAPH_CHUNK_SIZE": "512", "GGML_RDNA3_FAST_TOPK": "1",
    "GGML_RDNA3_FUSE_SWIGLU_Q8": "1", "GGML_RDNA3_FUSE_DRAFT_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_TAIL": "1", "GGML_RDNA3_GDN_MMQ_NORM": "1",
    "GGML_RDNA3_GDN_FUSE_CONV_PREP": "1", "GGML_RDNA3_MOE_FUSE_Q8": "1",
    "GGML_RDNA3_FUSE_SHARED_EXPERT": "1", "GGML_RDNA3_FUSE_HC_PRE_MLP": "1",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP": "1", "GGML_RDNA3_FUSE_INDEXER_TOPK": "1",
    "GGML_RDNA3_KV_PAD_STRIDE_FIX": "1", "GGML_RDNA3_DFLASH2_ATTN_MIX_TAP": "1",
    "GGML_RDNA3_BATCH_COPY": "1", "GGML_RDNA3_MAPPED_H2D": "0",
    "GGML_RDNA3_FUSE_DRAFT_CONV_NORM": "1", "GGML_RDNA3_FUSE_MOE_ROUTER_TOPK": "1",
    "GGML_RDNA3_FUSE_MOE_RED_SHGATE": "1", "GGML_RDNA3_QSA_FILL_TKM_DEFER": "1",
    "GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS": "1", "GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS": "1",
    "GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0": "1", "GGML_RDNA3_PERSISTENT_KPOOL_META": "1",
    "GGML_RDNA3_SPARSE_TOPK_COMPACT": "1", "GGML_RDNA3_SPARSE_FA_GQA8": "1",
}

PROMPTS = {
    "coding": bp.PROMPTS_CORE["coding"],
    "reasoning": bp.PROMPTS_CORE["reasoning"],
    "pt_br": bp.PROMPTS_EXTRA["pt_br"],
}

def run_cfg(label, n_max, extra_env):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(SERVER) + ":/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env.update(W18_ENV)
    env.update(extra_env)
    cmd = [
        SERVER, "-m", MODEL, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0",
        "--no-warmup", "--no-ui", "--host", "127.0.0.1", "--port", "8123",
    ]
    if n_max > 0:
        cmd += ["--spec-type", "draft-dflash2", "-md", DFLASH_V3, "--spec-draft-n-max", str(n_max)]
    log_f = open(f"/tmp/par_{label}.log", "w")
    p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    out = {}
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8123/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(0.5)
        for nm, pr in PROMPTS.items():
            body = json.dumps({"prompt": pr, "n_predict": 128, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False}).encode()
            req = urllib.request.Request("http://127.0.0.1:8123/completion", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            out[nm] = d.get("content", "")
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(timeout=15)
        except Exception: p.kill()
        log_f.close()
    return out

cfgs = [
    ("none", 0, {}),
    ("k3", 3, {}),
    ("k4_on", 4, {"GGML_RDNA3_WIDE_VERIFY_B6": "1"}),
    ("k4_off", 4, {"GGML_RDNA3_WIDE_VERIFY_B6": "0"}),
    ("k5_on", 5, {"GGML_RDNA3_WIDE_VERIFY_B6": "1"}),
]
res = {}
for lbl, k, e in cfgs:
    res[lbl] = run_cfg(lbl, k, e)

def common_prefix(a, b):
    i = 0
    for ca, cb in zip(a, b):
        if ca != cb: break
        i += 1
    return i

for nm in PROMPTS:
    print(f"\n=== {nm} (ref len={len(res['none'][nm])}) ===")
    ref = res["none"][nm]
    for lbl, _, _ in cfgs:
        txt = res[lbl][nm]
        cp = common_prefix(ref, txt)
        cp_k3 = common_prefix(res["k3"][nm], txt)
        print(f"  {lbl:8s}: len={len(txt):4d} match_none={cp:4d}/{len(ref):4d} match_k3={cp_k3:4d} | snippet={txt[:90]!r}")
    for lbl in ("k4_on", "k5_on"):
        if res[lbl][nm] != res["k3"][nm]:
            cp = common_prefix(res["k3"][nm], res[lbl][nm])
            print(f"    diff k3 vs {lbl} @char {cp}: k3={res['k3'][nm][max(0,cp-20):cp+40]!r} | {lbl}={res[lbl][nm][max(0,cp-20):cp+40]!r}")
