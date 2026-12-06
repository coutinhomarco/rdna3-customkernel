#!/usr/bin/env python3
"""Verify WS-1 (batched HIP checkpoint D2H/H2D & pre-prefill staging) and WS-2 (mapped pinned H2D)."""
import argparse, hashlib, json, os, re, shutil, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

SERVER_DIR = os.path.expanduser("~/Projects/llama.cpp-rocm/build/bin")
MODEL = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
DFLASH = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K-v2.gguf")

BASE_ENV = {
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))

def read_mem():
    vram = gtt = 0.0
    for c in ("card0", "card1", "card2"):
        vp = f"/sys/class/drm/{c}/device/mem_info_vram_used"
        gp = f"/sys/class/drm/{c}/device/mem_info_gtt_used"
        if os.path.exists(vp):
            v = int(open(vp).read().strip()) / 1048576.0
            g = int(open(gp).read().strip()) / 1048576.0
            if v > vram: vram, gtt = v, g
    return vram, gtt

def run_hcc(out_dir, extra_env, port=8115):
    if os.path.exists(out_dir): shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = SERVER_DIR + ":/opt/rocm/lib:/opt/rocm/lib/roctracer"
    env["HSA_TOOLS_LIB"] = "/opt/rocm/lib/roctracer/libroctracer_tool.so"
    env["ROCTRACER_PLUGIN_LIB"] = "libfile_plugin.so"
    env["ROCTRACER_DOMAIN"] = "hip"
    env["ROCP_OUTPUT_DIR"] = out_dir
    env["ROCTRACER_BUFFER_SIZE"] = "16777216"
    env.update(BASE_ENV)
    env.update(extra_env)
    cmd = [
        f"{SERVER_DIR}/llama-server", "-m", MODEL, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--cache-prompt", "--ctx-checkpoints", "8", "--no-ui", "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-dflash2", "-md", DFLASH, "--spec-draft-n-max", "3",
    ]
    log_f = open(os.path.join(out_dir, "srv.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        assert pb.wait_health(port, 120), "health failed"
        # Request 1: Prefill 1 (creates checkpoint!) + 16 tok decode
        r1 = post_req(port, P1, n_predict=16, cache_prompt=True)
        # Request 2: Shares PREFIX -> restores checkpoint + Prefill 2 + 32 tok decode!
        r2 = post_req(port, P2, n_predict=32, cache_prompt=True)
        sha1 = hashlib.sha256(r1.get("content", "").encode()).hexdigest()[:16]
        sha2 = hashlib.sha256(r2.get("content", "").encode()).hexdigest()[:16]
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except: proc.kill()
        log_f.close()

    hcc_f = [f for f in os.listdir(out_dir) if f.endswith("_hcc_ops_trace.txt")][0]
    ops = []
    with open(os.path.join(out_dir, hcc_f)) as f:
        for line in f:
            m = re.match(r"^(\d+):(\d+)\s+(\d+):(\d+)\s+(.+?):(\d+):(\d+)$", line.strip())
            if m:
                ops.append((int(m.group(1)), int(m.group(2)), int(m.group(4)), m.group(5)))
    # Count post-prefill CopyDeviceToHost bursts & batch_copy_kernel calls
    d2h_q0 = [o for o in ops if o[2] == 0 and "CopyDeviceToHost" in o[3]]
    bcopy  = [o for o in ops if "ggml_cuda_batch_copy_kernel" in o[3]]
    # Measure copy -> rdna3_batched_d2d_copy gaps in last 5 cycles
    argmax_idx = [i for i, o in enumerate(ops) if "argmax_f32_final" in o[3]]
    n_cyc = min(5, len(argmax_idx) - 1)
    win = ops[argmax_idx[-n_cyc - 1] + 1 : argmax_idx[-1] + 1]
    handoff_gaps = []
    h2d_in_win = 0
    for i in range(1, len(win)):
        if "CopyHostToDevice" in win[i][3]:
            h2d_in_win += 1
        if "rdna3_batched_d2d_copy" in win[i][3] and "Copy" in win[i-1][3]:
            handoff_gaps.append((win[i][0] - win[i-1][1]) / 1e3)
    tot_ops = len(win) / n_cyc
    act_ms = sum(o[1] - o[0] for o in win) / 1e6 / n_cyc
    bcopy_ms = sum(o[1] - o[0] for o in bcopy) / 1e6
    d2h_wall = (d2h_q0[-1][1] - d2h_q0[0][0]) / 1e6 if len(d2h_q0) > 1 else 0.0
    print(f"HCC [{os.path.basename(out_dir)}]: ops/cyc={tot_ops:.1f} act={act_ms:.3f}ms | q0_D2H={len(d2h_q0)} (span={d2h_wall:.1f}ms) | batch_copy_kern={len(bcopy)} ({bcopy_ms:.2f}ms GPU) | win_H2D={h2d_in_win/n_cyc:.1f}/cyc | copy->d2d_gaps_us={[round(x,1) for x in handoff_gaps[:6]]} | sha1={sha1} sha2={sha2}", flush=True)

def run_unprofiled(label, extra_env, out_dir, port=8116):
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = SERVER_DIR + ":/opt/rocm/lib"
    env.update(BASE_ENV)
    env.update(extra_env)
    trace_p = os.path.join(out_dir, f"trace_{label}.log")
    env["SPEC_TIMING_FILE"] = trace_p
    cmd = [
        f"{SERVER_DIR}/llama-server", "-m", MODEL, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--cache-prompt", "--ctx-checkpoints", "8", "--no-ui", "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-dflash2", "-md", DFLASH, "--spec-draft-n-max", "3",
    ]
    log_f = open(os.path.join(out_dir, f"srv_{label}.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        assert pb.wait_health(port, 120), "health failed"
        # Measure wall time of checkpoint creation + restore!
        t0 = time.perf_counter()
        r1 = post_req(port, P1, n_predict=16, cache_prompt=True)
        t1 = time.perf_counter()
        r2 = post_req(port, P2, n_predict=32, cache_prompt=True)
        t2 = time.perf_counter()
        # Measure steady-state 320-tok coding
        r3 = post_req(port, pb.CODING_PROMPT, n_predict=320, cache_prompt=False)
        vram, gtt = read_mem()
        sha1 = hashlib.sha256(r1.get("content", "").encode()).hexdigest()[:16]
        sha2 = hashlib.sha256(r2.get("content", "").encode()).hexdigest()[:16]
        sha3 = hashlib.sha256(r3.get("content", "").encode()).hexdigest()[:16]
        t3 = r3.get("timings", {})
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except: proc.kill()
        log_f.close()
    p = pb.parse_trace(trace_p)
    m = p["metrics_med_p95"]
    print(f"UNPROF [{label:14s}]: req1_ckpt={1000*(t1-t0):6.1f}ms req2_rest={1000*(t2-t1):6.1f}ms | coding={t3.get('predicted_per_second',0):6.2f} t/s step={m['step_total_ms']['med']:6.3f}/{m['step_total_ms']['p95']:6.3f}ms tgt={m['t_target_gpu_ms']['med']:6.3f} prep={m['t_target_prep_ms']['med']:5.3f} gap={m['t_draft_host_gap_ms']['med']:5.3f} | vram={vram:.0f} gtt={gtt:.0f} | sha={sha1}/{sha2}/{sha3}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cfg", action="append", required=True, help="label:K=V,K=V")
    args = ap.parse_args()
    for item in args.cfg:
        lbl, rest = item.split(":", 1)
        ed = dict(kv.split("=", 1) for kv in rest.split(",") if "=" in kv)
        run_hcc(os.path.join(args.out_dir, f"hcc_{lbl}"), ed)
        run_unprofiled(lbl, ed, args.out_dir)
