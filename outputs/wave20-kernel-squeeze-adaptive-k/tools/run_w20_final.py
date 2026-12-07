#!/usr/bin/env python3
"""Wave 20 End-to-End Track 1 + Track 2 Benchmark: DFlash2-Q6_K-v4 across 0K, 63.3K, 120K, and 12-session Agent Replay."""
import hashlib, json, os, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

BENCH = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0/bench_p0.py"
DFLASH_V4 = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v4.gguf"
LUT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/vocab_remap_98304.bin"
SERVER_BIN = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-server"
MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
OUT = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave20/w20_final_v4"
os.makedirs(OUT, exist_ok=True)

BASE_ENV = [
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

RUNS = [
    ("v4_0k_k3",       65536,  0,      "extended", 3, []),
    ("v4_0k_ak",       65536,  0,      "extended", 5, ["GGML_RDNA3_ADAPTIVE_K=1"]),
    ("v4_0k_ak_lut",   65536,  0,      "extended", 5, ["GGML_RDNA3_ADAPTIVE_K=1", f"GGML_RDNA3_DFLASH2_VOCAB_LUT={LUT}"]),
    ("v4_63k_ak",      65536,  58000,  "core",     5, ["GGML_RDNA3_ADAPTIVE_K=1"]),
    ("v4_63k_ak_lut",  65536,  58000,  "core",     5, ["GGML_RDNA3_ADAPTIVE_K=1", f"GGML_RDNA3_DFLASH2_VOCAB_LUT={LUT}"]),
    ("v4_120k_ak",     131072, 110000, "core",     5, ["GGML_RDNA3_ADAPTIVE_K=1"]),
    ("v4_120k_ak_lut", 131072, 110000, "core",     5, ["GGML_RDNA3_ADAPTIVE_K=1", f"GGML_RDNA3_DFLASH2_VOCAB_LUT={LUT}"]),
]

summary = []
for label, ctx, depth_tok, suite, n_max, extra in RUNS:
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p):
        os.remove(trace_p)
    cmd = [
        sys.executable, BENCH,
        "--label", label, "--ctx", str(ctx), "--depth-tokens", str(depth_tok),
        "--ub", "512", "--spec-type", "draft-dflash2", "--dflash", DFLASH_V4,
        "--n-max", str(n_max), "--suite", suite, "--n-predict", "256", "--port", "8128",
        "--out-json", out_j, "--env", f"SPEC_TIMING_FILE={trace_p}",
    ]
    for kv in BASE_ENV + extra:
        cmd += ["--env", kv]
    t0 = time.time()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    dt = time.time() - t0
    d = json.load(open(out_j))
    tr = pb.parse_trace(trace_p) if os.path.exists(trace_p) else {}
    m = tr.get("metrics_med_p95", {})
    gs = tr.get("graph_stats", {})
    tr_sum = {
        "step_med_ms": m.get("step_total_ms", {}).get("med", 0.0),
        "tgt_gpu_med_ms": m.get("t_target_gpu_ms", {}).get("med", 0.0),
        "dft_fwd_med_ms": m.get("t_draft_fwd_gpu_ms", {}).get("med", 0.0),
        "bld_med_ms": m.get("t_target_build_ms", {}).get("med", 0.0),
        "tgt_upd": gs.get("TGT", {}).get("graph_upd", -1),
        "eager_total": tr.get("eager_total", -1),
    }
    d["trace"] = tr_sum
    json.dump(d, open(out_j, "w"), indent=2)
    r = d["runs"]
    parts = " | ".join(f"{nm}={v['pred_tps']:.1f}(AL={1+v['mean_accepted']:.2f},d={v['draft_n']/v['steps']:.2f})" for nm, v in r.items())
    line = (
        f"{label:15s} ({dt:3.0f}s) core={d['core_avg_tps']:6.2f} all={d['all_avg_tps']:6.2f} "
        f"step={tr_sum['step_med_ms']:5.2f}ms tgt={tr_sum['tgt_gpu_med_ms']:5.2f}ms dft={tr_sum['dft_fwd_med_ms']:4.2f}ms "
        f"upd={tr_sum['tgt_upd']} eager={tr_sum['eager_total']} "
        f"vram={d['vram_mib']:.1f} gtt={d['gtt_mib']:.1f} | {parts}"
    )
    print(line, flush=True)
    summary.append(line)

# 12-session held-out coding-agent replay
PROMPTS = [json.loads(ln) for ln in open("/home/marco/Projects/dflash2-train/data/heldout_agent_replay.jsonl") if ln.strip()][:12]
for label, n_max, extra in [
    ("v4_agent12_k3",     3, []),
    ("v4_agent12_ak",     5, ["GGML_RDNA3_ADAPTIVE_K=1"]),
    ("v4_agent12_ak_lut", 5, ["GGML_RDNA3_ADAPTIVE_K=1", f"GGML_RDNA3_DFLASH2_VOCAB_LUT={LUT}"]),
]:
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p):
        os.remove(trace_p)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(SERVER_BIN) + ":/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if os.path.exists("/usr/lib/libjemalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    for kv in BASE_ENV + extra:
        ek, ev = kv.split("=", 1)
        env[ek] = ev
    env["SPEC_TIMING_FILE"] = trace_p
    cmd = [
        SERVER_BIN, "-m", MODEL_TGT, "-md", DFLASH_V4, "--device", "ROCm0",
        "-ngl", "99", "--fit", "off", "-c", "32768", "-np", "1", "-b", "512", "-ub", "512",
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup", "--no-ui",
        "--spec-type", "draft-dflash2", "--spec-draft-n-max", str(n_max),
        "--host", "127.0.0.1", "--port", "8129",
    ]
    log_f = open(os.path.join(OUT, f"srv_{label}.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t_end = time.time() + 120
        while time.time() < t_end:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8129/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(0.5)
        rows = []
        for idx, item in enumerate(PROMPTS):
            body = json.dumps({
                "prompt": item["prompt"], "n_predict": 256, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "cache_prompt": False,
            }).encode()
            req = urllib.request.Request("http://127.0.0.1:8129/completion", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                r = json.loads(resp.read().decode())
            t = r.get("timings", {})
            pn = t.get("predicted_n", 0)
            da = t.get("draft_n_accepted", 0)
            dn = t.get("draft_n", 0)
            steps = max(1, pn - da)
            rows.append({
                "id": item.get("id", idx),
                "tps": round(t.get("predicted_per_second", 0.0), 2),
                "al": round(1.0 + da / steps, 4),
                "mean_d": round(dn / steps, 3),
                "ms_step": round(t.get("predicted_ms", 0.0) / steps, 2),
                "sha": hashlib.sha256(r.get("content", "").encode()).hexdigest()[:16],
            })
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except Exception: proc.kill()
        log_f.close()
    tr = pb.parse_trace(trace_p) if os.path.exists(trace_p) else {}
    m = tr.get("metrics_med_p95", {})
    gs = tr.get("graph_stats", {})
    avg_tps = sum(x["tps"] for x in rows) / len(rows)
    avg_al = sum(x["al"] for x in rows) / len(rows)
    avg_d = sum(x["mean_d"] for x in rows) / len(rows)
    out = {
        "label": label, "avg_tps": round(avg_tps, 2), "avg_al": round(avg_al, 4), "avg_d": round(avg_d, 3),
        "step_med_ms": m.get("step_total_ms", {}).get("med", 0.0),
        "tgt_gpu_med_ms": m.get("t_target_gpu_ms", {}).get("med", 0.0),
        "dft_fwd_med_ms": m.get("t_draft_fwd_gpu_ms", {}).get("med", 0.0),
        "tgt_upd": gs.get("TGT", {}).get("graph_upd", -1),
        "eager_total": tr.get("eager_total", -1),
        "rows": rows,
    }
    json.dump(out, open(out_j, "w"), indent=2)
    line = (
        f"{label:18s} avg_tps={avg_tps:6.2f} avg_AL={avg_al:.3f} avg_d={avg_d:.2f} "
        f"step={out['step_med_ms']:5.2f}ms tgt={out['tgt_gpu_med_ms']:5.2f}ms dft={out['dft_fwd_med_ms']:4.2f}ms "
        f"upd={out['tgt_upd']} eager={out['eager_total']}"
    )
    print(line, flush=True)
    summary.append(line)

open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(summary) + "\n")
print("ALL DONE!", flush=True)
