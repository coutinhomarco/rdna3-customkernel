#!/usr/bin/env python3
"""Wave 18 Long-Context Knee Attribution Profiler (Pass 1 Unprofiled Ladder + Pass 2 roctracer HCC)."""
import argparse, hashlib, json, os, re, shutil, signal, statistics, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/v2_p0")
import phase0_bench as pb
import bench_p0 as bp

SERVER_DIR = os.path.expanduser("~/Projects/llama.cpp-rocm/build/bin")
MODEL = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
DFLASH = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf")

W17_ENV = {
    "GGML_RDNA3_Q8_SMALL_K": "2",
    "GGML_RDNA3_FUSE_MMVQ_SCALE": "0",
    "GGML_RDNA3_FUSE_SHGATE": "1",
    "GGML_RDNA3_FUSE_SHGATE_FULL": "1",
    "GGML_RDNA3_ROCBLAS_TUNE": "1",
    "GGML_RDNA3_QSA_ROWS": "1",
    "GGML_RDNA3_FUSE_MMQ_GLU": "1",
    "GGML_RDNA3_MMVQ_MMID_MAX": "8",
    "GGML_RDNA3_MULTI_GRAPH": "1",
    "GGML_RDNA3_DFLASH2_SKIP_ANCHOR": "1",
    "GGML_RDNA3_FUSE_DFLASH2_CONV": "1",
    "GGML_RDNA3_MMVQ_B4_WIDE": "1",
    "GGML_RDNA3_FUSE_FILL_REPEAT": "1",
    "GGML_RDNA3_DFLASH2_VOCAB_TRIM": "98304",
    "GGML_CUDA_GRAPH_CHUNK_SIZE": "512",
    "GGML_RDNA3_FAST_TOPK": "1",
    "GGML_RDNA3_FUSE_SWIGLU_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_TAIL": "1",
    "GGML_RDNA3_GDN_MMQ_NORM": "1",
    "GGML_RDNA3_GDN_FUSE_CONV_PREP": "1",
    "GGML_RDNA3_MOE_FUSE_Q8": "1",
    "GGML_RDNA3_FUSE_SHARED_EXPERT": "1",
    "GGML_RDNA3_FUSE_HC_PRE_MLP": "1",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP": "1",
    "GGML_RDNA3_FUSE_INDEXER_TOPK": "1",
    "GGML_RDNA3_KV_PAD_STRIDE_FIX": "1",
    "GGML_RDNA3_DFLASH2_ATTN_MIX_TAP": "1",
    "GGML_RDNA3_BATCH_COPY": "1",
    "GGML_RDNA3_MAPPED_H2D": "0",
    "GGML_RDNA3_FUSE_DRAFT_CONV_NORM": "1",
    "GGML_RDNA3_FUSE_MOE_ROUTER_TOPK": "1",
    "GGML_RDNA3_FUSE_MOE_RED_SHGATE": "1",
    "GGML_RDNA3_QSA_FILL_TKM_DEFER": "1",
    "GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS": "1",
    "GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS": "1",
}

POINTS = [
    ("P0", 0,      65536),
    ("P1", 1450,   65536),
    ("P2", 7500,   65536),
    ("P3", 58000,  65536),
    ("P4", 110000, 131072),
]

WARMUP_TAIL = "<|im_start|>user\nList the integers from 1 to 60 separated by commas, no explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"

def make_prefix(depth_tokens):
    if depth_tokens <= 0:
        return ""
    chunk = "The quick brown fox jumps over the lazy dog while computing matrix multiplications on RDNA3 GPUs with high bandwidth memory. "
    reps = max(1, depth_tokens // 22)
    return "<|im_start|>system\n" + (chunk * reps) + "<|im_end|>\n"

def post_req(port, prompt, n_predict, cache_prompt):
    body = json.dumps({
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
        "top_k": 1, "seed": 42, "cache_prompt": cache_prompt, "slot_id": 0,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

def run_point(name, depth_tokens, ctx, out_dir, mode="unprof", n_predict=96, port=8121):
    pdir = os.path.join(out_dir, f"{mode}_{name}")
    if os.path.exists(pdir):
        shutil.rmtree(pdir)
    os.makedirs(pdir, exist_ok=True)

    env = os.environ.copy()
    env.update(W17_ENV)
    if mode == "hcc":
        env.pop("LD_PRELOAD", None)
        env["LD_LIBRARY_PATH"] = SERVER_DIR + ":/opt/rocm/lib:/opt/rocm/lib/roctracer"
        env["HSA_TOOLS_LIB"] = "/opt/rocm/lib/roctracer/libroctracer_tool.so"
        env["ROCTRACER_PLUGIN_LIB"] = "libfile_plugin.so"
        env["ROCTRACER_DOMAIN"] = "hip"
        env["ROCP_OUTPUT_DIR"] = pdir
        env["ROCTRACER_BUFFER_SIZE"] = "16777216"
    else:
        if os.path.exists("/usr/lib/libjemalloc.so.2"):
            env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
        env["LD_LIBRARY_PATH"] = SERVER_DIR + ":/opt/rocm/lib"
        env["SPEC_TIMING_FILE"] = os.path.join(pdir, "spec_timing.log")

    cmd = [
        f"{SERVER_DIR}/llama-server", "-m", MODEL, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", str(ctx), "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-dflash2", "-md", DFLASH, "--spec-draft-n-max", "3",
    ]
    log_f = open(os.path.join(pdir, "srv.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    prefix = make_prefix(depth_tokens)
    try:
        assert pb.wait_health(port, 180), f"{name} health failed"
        # Warmup: fills prefix KV cache + captures all HIP graphs + warms GPU clocks to steady DPM state
        r_warm = post_req(port, prefix + WARMUP_TAIL, n_predict=64, cache_prompt=(depth_tokens > 0))
        # Measurement request: reuses cached prefix, prefills tail, then steady decode
        ts = bp.TelemetrySampler(card="card1", hz=5.0)
        ts.start()
        r = post_req(port, prefix + pb.CODING_PROMPT, n_predict=n_predict, cache_prompt=(depth_tokens > 0))
        tel = ts.stop_summary()
        vram, gtt = bp.read_drm_mem()
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=20)
        except: proc.kill()
        log_f.close()

    t = r.get("timings", {})
    pred_n = t.get("predicted_n", 0)
    draft_acc = t.get("draft_n_accepted", 0)
    steps = max(1, pred_n - draft_acc)
    res = {
        "point": name, "mode": mode, "ctx": ctx, "depth_req": depth_tokens,
        "cache_n": t.get("cache_n", 0), "prompt_n": t.get("prompt_n", 0),
        "pred_n": pred_n, "draft_n": t.get("draft_n", 0), "draft_acc": draft_acc,
        "steps": steps, "tok_per_step": round(pred_n / steps, 4),
        "pred_tps": round(t.get("predicted_per_second", 0.0), 2),
        "ms_per_step_srv": round(t.get("predicted_ms", 0.0) / steps, 3),
        "vram_mib": round(vram, 1), "gtt_mib": round(gtt, 1),
        "telemetry": tel,
        "sha": hashlib.sha256(r.get("content", "").encode()).hexdigest()[:16],
    }
    if mode == "unprof":
        parsed = pb.parse_trace(os.path.join(pdir, "spec_timing.log"))
        res["trace"] = parsed
        m = parsed["metrics_med_p95"]
        gs = parsed["graph_stats"]["TGT"]
        host_ms = m["step_total_ms"]["med"] - (m["t_target_gpu_ms"]["med"] + m["t_draft_kv_gpu_ms"]["med"] + m["t_draft_fwd_gpu_ms"]["med"])
        print(
            f"UNPROF {name} [cache={res['cache_n']:6d}]: step={m['step_total_ms']['med']:6.3f}/{m['step_total_ms']['p95']:6.3f}ms "
            f"tgt={m['t_target_gpu_ms']['med']:6.3f} kv={m['t_draft_kv_gpu_ms']['med']:5.3f} fwd={m['t_draft_fwd_gpu_ms']['med']:5.3f} "
            f"host={host_ms:5.3f}ms | {res['pred_tps']:6.2f} t/s (AL={res['tok_per_step']:.2f}) | "
            f"TGT_g={gs['graph_hit']}/{gs['total']} upd={gs['graph_upd']} eag={gs['eager']} | "
            f"vram={res['vram_mib']:.0f} gtt={res['gtt_mib']:.0f} | sclk={tel.get('median_sclk_mhz')} mclk={tel.get('median_mclk_mhz')} pwr={tel.get('mean_power_w')}W",
            flush=True
        )
    else:
        hcc_files = [f for f in os.listdir(pdir) if f.endswith("_hcc_ops_trace.txt")]
        res["hcc_file"] = os.path.join(pdir, hcc_files[0]) if hcc_files else ""
        print(
            f"HCC    {name} [cache={res['cache_n']:6d}]: pred_n={pred_n} steps={steps} vram={res['vram_mib']:.0f} gtt={res['gtt_mib']:.0f} "
            f"sclk={tel.get('median_sclk_mhz')} mclk={tel.get('median_mclk_mhz')} file={os.path.basename(res['hcc_file'])}",
            flush=True
        )
    with open(os.path.join(pdir, "summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["unprof", "hcc"], required=True)
    ap.add_argument("--points", default="P0,P1,P2,P3,P4")
    ap.add_argument("--n-predict", type=int, default=96)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    want = set(args.points.split(","))
    out = {}
    for name, depth, ctx in POINTS:
        if name in want:
            out[name] = run_point(name, depth, ctx, args.out_dir, mode=args.mode, n_predict=args.n_predict)
    with open(os.path.join(args.out_dir, f"summary_{args.mode}.json"), "w") as f:
        json.dump(out, f, indent=2)
