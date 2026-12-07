#!/usr/bin/env python3
"""Compare DFlash2-Q6_K-v4-a80 + LUT and DFlash2-Q6_K-v3 + LUT across 0K, 63.3K, 120K, and agent12."""
import hashlib, json, os, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

BENCH = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0/bench_p0.py"
DFLASH_V3 = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v3.gguf"
DFLASH_V4_80 = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v4-a80.gguf"
LUT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/vocab_remap_98304.bin"
SERVER_BIN = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-server"
MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
OUT = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave20/w20_final_v4"

FLAGS = [
    "GGML_RDNA3_DFLASH2_VOCAB_TRIM=98304",
    f"GGML_RDNA3_DFLASH2_VOCAB_LUT={LUT}",
    "GGML_RDNA3_ADAPTIVE_K=1",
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

RUNS = [
    ("v4a80_0k_ak_lut",   DFLASH_V4_80, 65536,  0,      "extended"),
    ("v4a80_63k_ak_lut",  DFLASH_V4_80, 65536,  58000,  "core"),
    ("v4a80_120k_ak_lut", DFLASH_V4_80, 131072, 110000, "core"),
    ("v3_120k_ak_lut",    DFLASH_V3,    131072, 110000, "core"),
]

for label, dflash, ctx, depth_tok, suite in RUNS:
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p): os.remove(trace_p)
    cmd = [
        sys.executable, BENCH,
        "--label", label, "--ctx", str(ctx), "--depth-tokens", str(depth_tok),
        "--ub", "512", "--spec-type", "draft-dflash2", "--dflash", dflash,
        "--n-max", "5", "--suite", suite, "--n-predict", "256", "--port", "8130",
        "--out-json", out_j, "--env", f"SPEC_TIMING_FILE={trace_p}",
    ]
    for kv in FLAGS: cmd += ["--env", kv]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    d = json.load(open(out_j))
    tr = pb.parse_trace(trace_p) if os.path.exists(trace_p) else {}
    m = tr.get("metrics_med_p95", {}); gs = tr.get("graph_stats", {})
    r = d["runs"]
    parts = " | ".join(f"{nm}={v['pred_tps']:.1f}(AL={1+v['mean_accepted']:.2f})" for nm, v in r.items())
    print(f"{label:18s} core={d['core_avg_tps']:6.2f} all={d['all_avg_tps']:6.2f} step={m.get('step_total_ms',{}).get('med',0):5.2f}ms upd={gs.get('TGT',{}).get('graph_upd',-1)} vram={d['vram_mib']:.1f} gtt={d['gtt_mib']:.1f} | {parts}", flush=True)

PROMPTS = [json.loads(ln) for ln in open("/home/marco/Projects/dflash2-train/data/heldout_agent_replay.jsonl") if ln.strip()][:12]
for label, dflash in [("v4a80_agent12_ak_lut", DFLASH_V4_80), ("v3_agent12_ak_lut", DFLASH_V3)]:
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p): os.remove(trace_p)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(SERVER_BIN) + ":/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if os.path.exists("/usr/lib/libjemalloc.so.2"): env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    for kv in FLAGS:
        ek, ev = kv.split("=", 1); env[ek] = ev
    env["SPEC_TIMING_FILE"] = trace_p
    cmd = [
        SERVER_BIN, "-m", MODEL_TGT, "-md", dflash, "--device", "ROCm0",
        "-ngl", "99", "--fit", "off", "-c", "32768", "-np", "1", "-b", "512", "-ub", "512",
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup", "--no-ui",
        "--spec-type", "draft-dflash2", "--spec-draft-n-max", "5",
        "--host", "127.0.0.1", "--port", "8131",
    ]
    log_f = open(os.path.join(OUT, f"srv_{label}.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t_end = time.time() + 120
        while time.time() < t_end:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8131/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(0.5)
        rows = []
        for idx, item in enumerate(PROMPTS):
            body = json.dumps({
                "prompt": item["prompt"], "n_predict": 256, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "cache_prompt": False,
            }).encode()
            req = urllib.request.Request("http://127.0.0.1:8131/completion", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                r = json.loads(resp.read().decode())
            t = r.get("timings", {})
            pn = t.get("predicted_n", 0); da = t.get("draft_n_accepted", 0); dn = t.get("draft_n", 0)
            steps = max(1, pn - da)
            rows.append({"id": item.get("id", idx), "tps": round(t.get("predicted_per_second", 0.0), 2), "al": round(1.0 + da / steps, 4), "mean_d": round(dn / steps, 3)})
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except Exception: proc.kill()
        log_f.close()
    avg_tps = sum(x["tps"] for x in rows) / len(rows)
    avg_al = sum(x["al"] for x in rows) / len(rows)
    json.dump({"label": label, "avg_tps": round(avg_tps, 2), "avg_al": round(avg_al, 4), "rows": rows}, open(out_j, "w"), indent=2)
    print(f"{label:22s} avg_tps={avg_tps:6.2f} avg_AL={avg_al:.3f}", flush=True)
