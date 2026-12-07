#!/usr/bin/env python3
"""Fast, unprofiled A/B + 0-ULP parity + SPEC_TIMING_FILE harness for Wave 20."""
import argparse, hashlib, json, os, signal, statistics, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

SERVER_DIR = os.path.expanduser("~/Projects/llama.cpp-rocm/build/bin")
MODEL = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
DFLASH_V3 = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v3.gguf")
DFLASH_V2 = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf")

W18_ENV = {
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
    "GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0": "1",
    "GGML_RDNA3_PERSISTENT_KPOOL_META": "1",
    "GGML_RDNA3_SPARSE_TOPK_COMPACT": "1",
    "GGML_RDNA3_SPARSE_FA_GQA8": "1",
}

PREFIX = "<|im_start|>system\n" + ("RDNA3 GPU speculative decoding benchmark prefix line with matrix ops and cache verification. " * 25) + "<|im_end|>\n"
P1 = PREFIX + pb.CODING_PROMPT
P2 = PREFIX + "<|im_start|>user\nWrite a 5-line C++ function to reverse a vector.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"


def post_req(port, prompt, n_predict=16, cache_prompt=True):
    body = json.dumps({
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
        "top_k": 1, "seed": 42, "cache_prompt": cache_prompt, "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_mem():
    vram = gtt = 0.0
    for c in ("card0", "card1", "card2"):
        vp = f"/sys/class/drm/{c}/device/mem_info_vram_used"
        gp = f"/sys/class/drm/{c}/device/mem_info_gtt_used"
        if os.path.exists(vp):
            v = int(open(vp).read().strip()) / 1048576.0
            g = int(open(gp).read().strip()) / 1048576.0
            if v > vram:
                vram, gtt = v, g
    return vram, gtt


def parse_trace(path):
    if not os.path.exists(path):
        return {}
    tr = pb.parse_trace(path)
    m = tr.get("metrics_med_p95", {})
    gs = tr.get("graph_stats", {})
    return {
        "n_cycles": tr.get("n_cycles_analyzed", 0),
        "step_med_ms": m.get("step_total_ms", {}).get("med", 0.0),
        "step_p95_ms": m.get("step_total_ms", {}).get("p95", 0.0),
        "tgt_gpu_med_ms": m.get("t_target_gpu_ms", {}).get("med", 0.0),
        "tgt_gpu_p95_ms": m.get("t_target_gpu_ms", {}).get("p95", 0.0),
        "dft_kv_med_ms": m.get("t_draft_kv_gpu_ms", {}).get("med", 0.0),
        "dft_fwd_med_ms": m.get("t_draft_fwd_gpu_ms", {}).get("med", 0.0),
        "tgt_inp_med_ms": m.get("t_target_inp_ms", {}).get("med", 0.0),
        "tgt_upd": gs.get("TGT", {}).get("graph_upd", -1),
        "eager_total": tr.get("eager_total", -1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", default="/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/wave20")
    ap.add_argument("--n-max", type=int, default=3)
    ap.add_argument("--dflash", default=DFLASH_V3)
    ap.add_argument("--port", type=int, default=8120)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--fusion-stats", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = SERVER_DIR + ":/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if os.path.exists("/usr/lib/libjemalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    env.update(W18_ENV)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    if a.fusion_stats:
        env["GGML_RDNA3_FUSION_STATS"] = "1"
    trace_p = os.path.join(a.out_dir, f"trace_{a.label}.log")
    if os.path.exists(trace_p):
        os.remove(trace_p)
    env["SPEC_TIMING_FILE"] = trace_p

    cmd = [
        f"{SERVER_DIR}/llama-server", "-m", MODEL, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--cache-prompt", "--ctx-checkpoints", "8", "--no-ui", "--host", "127.0.0.1", "--port", str(a.port),
        "--spec-type", "draft-dflash2", "-md", a.dflash, "--spec-draft-n-max", str(a.n_max),
    ]
    log_p = os.path.join(a.out_dir, f"srv_{a.label}.log")
    log_f = open(log_p, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t_end = time.time() + 120
        healthy = False
        while time.time() < t_end:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (rc={proc.returncode}), see {log_p}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.5)
        assert healthy, f"health timed out, see {log_p}"
        # Warmup GPU clocks
        post_req(a.port, "Hello", n_predict=16, cache_prompt=False)
        r1 = post_req(a.port, P1, n_predict=16, cache_prompt=True)
        r2 = post_req(a.port, P2, n_predict=32, cache_prompt=True)
        # 2 repeats of 320-tok coding so steady-state clocks & graphs are locked
        r3a = post_req(a.port, pb.CODING_PROMPT, n_predict=320, cache_prompt=False)
        r3b = post_req(a.port, pb.CODING_PROMPT, n_predict=320, cache_prompt=False)
        vram, gtt = read_mem()
        sha1 = hashlib.sha256(r1.get("content", "").encode()).hexdigest()[:16]
        sha2 = hashlib.sha256(r2.get("content", "").encode()).hexdigest()[:16]
        sha3a = hashlib.sha256(r3a.get("content", "").encode()).hexdigest()[:16]
        sha3b = hashlib.sha256(r3b.get("content", "").encode()).hexdigest()[:16]
        t3a = r3a.get("timings", {})
        t3b = r3b.get("timings", {})
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()

    tr = parse_trace(trace_p)
    res = {
        "label": a.label,
        "n_max": a.n_max,
        "tps_a": round(t3a.get("predicted_per_second", 0.0), 2),
        "tps_b": round(t3b.get("predicted_per_second", 0.0), 2),
        "draft_acc": t3b.get("draft_n_accepted", 0),
        "draft_n": t3b.get("draft_n", 0),
        "shas": [sha1, sha2, sha3a, sha3b],
        "vram_mib": round(vram, 1),
        "gtt_mib": round(gtt, 1),
        "trace": tr,
    }
    print(json.dumps(res, indent=2))
    out_j = os.path.join(a.out_dir, f"ab_{a.label}.json")
    json.dump(res, open(out_j, "w"), indent=2)


if __name__ == "__main__":
    main()
