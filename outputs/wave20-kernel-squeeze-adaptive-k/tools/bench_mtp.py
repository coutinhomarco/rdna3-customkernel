#!/usr/bin/env python3
"""Benchmark Qwen4 native draft-mtp across 0K, 63.3K, 120K, and 12-session Agent Replay."""
import argparse, hashlib, json, os, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

BENCH = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0/bench_p0.py"
SERVER_BIN = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-server"
MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
OUT = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave20/mtp_eval"
os.makedirs(OUT, exist_ok=True)

BASE_ENV = [
    "GGML_RDNA3_FAST_TOPK=1", "GGML_RDNA3_FUSE_SWIGLU_Q8=1", "GGML_RDNA3_FUSE_DRAFT_Q8=1",
    "GGML_RDNA3_GDN_MMQ_NORM=1", "GGML_RDNA3_GDN_FUSE_CONV_PREP=1",
    "GGML_RDNA3_MOE_FUSE_Q8=1", "GGML_RDNA3_FUSE_SHARED_EXPERT=1", "GGML_RDNA3_FUSE_HC_PRE_MLP=1",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP=1", "GGML_RDNA3_FUSE_INDEXER_TOPK=1", "GGML_RDNA3_KV_PAD_STRIDE_FIX=1",
    "GGML_RDNA3_BATCH_COPY=1", "GGML_RDNA3_MAPPED_H2D=0",
    "GGML_RDNA3_FUSE_MOE_ROUTER_TOPK=1", "GGML_RDNA3_FUSE_MOE_RED_SHGATE=1",
    "GGML_RDNA3_QSA_FILL_TKM_DEFER=1", "GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS=1", "GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS=1",
    "GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0=1", "GGML_RDNA3_PERSISTENT_KPOOL_META=1", "GGML_RDNA3_SPARSE_TOPK_COMPACT=1",
    "GGML_RDNA3_SPARSE_FA_GQA8=1",
]


def run_p0(label, ctx, depth_tok, suite, n_max, extra_env=None, port=8135):
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p):
        os.remove(trace_p)
    # Note: draft-mtp uses embedded blk.40, so we do NOT pass -md!
    cmd = [
        sys.executable, BENCH,
        "--label", label, "--ctx", str(ctx), "--depth-tokens", str(depth_tok),
        "--ub", "512", "--spec-type", "none",
        "--suite", suite, "--n-predict", "256", "--port", str(port),
        "--out-json", out_j, "--env", f"SPEC_TIMING_FILE={trace_p}",
        "--server-arg=--spec-type", "--server-arg=draft-mtp",
        "--server-arg=--spec-draft-n-max", f"--server-arg={n_max}",
    ]
    for kv in BASE_ENV + (extra_env or []):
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
        "tgt_upd": gs.get("TGT", {}).get("graph_upd", -1),
        "eager_total": tr.get("eager_total", -1),
    }
    d["trace"] = tr_sum
    json.dump(d, open(out_j, "w"), indent=2)
    r = d["runs"]
    parts = " | ".join(f"{nm}={v['pred_tps']:.1f}(AL={1+v['mean_accepted']:.2f})" for nm, v in r.items())
    print(
        f"{label:18s} ({dt:3.0f}s) core={d['core_avg_tps']:6.2f} all={d['all_avg_tps']:6.2f} "
        f"step={tr_sum['step_med_ms']:5.2f}ms tgt={tr_sum['tgt_gpu_med_ms']:5.2f}ms dft={tr_sum['dft_fwd_med_ms']:4.2f}ms "
        f"upd={tr_sum['tgt_upd']} eager={tr_sum['eager_total']} "
        f"vram={d['vram_mib']:.1f} gtt={d['gtt_mib']:.1f} | {parts}",
        flush=True,
    )


def run_agent12(label, n_max, extra_env=None, port=8136):
    PROMPTS = [json.loads(ln) for ln in open("/home/marco/Projects/dflash2-train/data/heldout_agent_replay.jsonl") if ln.strip()][:12]
    out_j = os.path.join(OUT, f"{label}.json")
    trace_p = os.path.join(OUT, f"trace_{label}.log")
    if os.path.exists(trace_p):
        os.remove(trace_p)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(SERVER_BIN) + ":/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if os.path.exists("/usr/lib/libjemalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    for kv in BASE_ENV + (extra_env or []):
        ek, ev = kv.split("=", 1)
        env[ek] = ev
    env["SPEC_TIMING_FILE"] = trace_p
    cmd = [
        SERVER_BIN, "-m", MODEL_TGT, "--device", "ROCm0",
        "-ngl", "99", "--fit", "off", "-c", "32768", "-np", "1", "-b", "512", "-ub", "512",
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup", "--no-ui",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max),
        "--host", "127.0.0.1", "--port", str(port),
    ]
    log_f = open(os.path.join(OUT, f"srv_{label}.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t_end = time.time() + 120
        while time.time() < t_end:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        rows = []
        for idx, item in enumerate(PROMPTS):
            body = json.dumps({
                "prompt": item["prompt"], "n_predict": 256, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "cache_prompt": False,
            }).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"})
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
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()
    tr = pb.parse_trace(trace_p) if os.path.exists(trace_p) else {}
    m = tr.get("metrics_med_p95", {})
    gs = tr.get("graph_stats", {})
    avg_tps = sum(x["tps"] for x in rows) / len(rows)
    avg_al = sum(x["al"] for x in rows) / len(rows)
    out = {
        "label": label, "avg_tps": round(avg_tps, 2), "avg_al": round(avg_al, 4),
        "step_med_ms": m.get("step_total_ms", {}).get("med", 0.0),
        "tgt_gpu_med_ms": m.get("t_target_gpu_ms", {}).get("med", 0.0),
        "dft_fwd_med_ms": m.get("t_draft_fwd_gpu_ms", {}).get("med", 0.0),
        "tgt_upd": gs.get("TGT", {}).get("graph_upd", -1),
        "eager_total": tr.get("eager_total", -1),
        "rows": rows,
    }
    json.dump(out, open(out_j, "w"), indent=2)
    print(
        f"{label:18s} avg_tps={avg_tps:6.2f} avg_AL={avg_al:.3f} "
        f"step={out['step_med_ms']:5.2f}ms tgt={out['tgt_gpu_med_ms']:5.2f}ms dft={out['dft_fwd_med_ms']:4.2f}ms "
        f"upd={out['tgt_upd']} eager={out['eager_total']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["old_0k", "new_full"], required=True)
    args = ap.parse_args()
    if args.mode == "old_0k":
        for k in (2, 3):
            run_p0(f"mtp_old_0k_k{k}", 65536, 0, "extended", k)
    else:
        for k in (2, 3, 4):
            run_p0(f"mtp_new_0k_k{k}", 65536, 0, "extended", k)
        for k in (2, 3, 4):
            run_p0(f"mtp_new_63k_k{k}", 65536, 58000, "core", k)
        for k in (2, 3, 4):
            run_p0(f"mtp_new_120k_k{k}", 131072, 110000, "core", k)
        for k in (2, 3, 4):
            run_agent12(f"mtp_new_agent12_k{k}", k)


if __name__ == "__main__":
    main()
