#!/usr/bin/env python3
"""Phase 4.3: Re-sweep dflash2 --spec-draft-n-max in {3, 4, 5, 6, 7} across coding, reasoning, tool_call."""
import hashlib, json, os, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase0_bench as pb

PROMPTS = {
    "coding": (
        "<|im_start|>user\nWrite a clean, idiomatic C++20 lock-free ring buffer "
        "(SPSC) with power-of-two capacity, acquire/release memory ordering, and "
        "a brief benchmark main().<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "reasoning": (
        "<|im_start|>user\nProve step by step that for any prime p > 3, "
        "p^2 - 1 is divisible by 24, and compute the sum of the first 10 such values.<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "tool_call": (
        "<|im_start|>user\nGenerate a JSON array of 6 tool calls to inspect a Linux server's "
        "CPU, memory, disk I/O, GPU VRAM, systemd services, and open TCP ports. Output only JSON.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
}

OUT = os.environ.get("KSWEEP_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ksweep_out"))
os.makedirs(OUT, exist_ok=True)

server_dir = os.path.expanduser("~/Projects/llama.cpp-rocm/build/bin")
model = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
dflash = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K.gguf")

base_env = os.environ.copy()
base_env["LD_LIBRARY_PATH"] = server_dir + ":/opt/rocm/lib" + (":" + base_env["LD_LIBRARY_PATH"] if base_env.get("LD_LIBRARY_PATH") else "")
for k, v in [
    ("GGML_RDNA3_Q8_SMALL_K", "2"), ("GGML_RDNA3_FUSE_MMVQ_SCALE", "0"),
    ("GGML_RDNA3_FUSE_SHGATE", "1"), ("GGML_RDNA3_FUSE_SHGATE_FULL", "1"),
    ("GGML_RDNA3_ROCBLAS_TUNE", "1"), ("GGML_RDNA3_QSA_ROWS", "1"),
    ("GGML_RDNA3_FUSE_MMQ_GLU", "1"), ("GGML_RDNA3_MMVQ_MMID_MAX", "8"),
    ("GGML_RDNA3_MULTI_GRAPH", "1"), ("GGML_RDNA3_DFLASH2_SKIP_ANCHOR", "1"),
    ("GGML_RDNA3_FUSE_DFLASH2_CONV", "1"), ("GGML_RDNA3_MMVQ_B4_WIDE", "1"),
    ("GGML_RDNA3_FUSE_FILL_REPEAT", "1"), ("GGML_RDNA3_DFLASH2_VOCAB_TRIM", "98304"),
    ("GGML_CUDA_GRAPH_CHUNK_SIZE", "512"),
]:
    base_env[k] = v

results = {}
for k_max in [3, 4, 5, 6, 7]:
    results[str(k_max)] = {}
    trace_coding = os.path.join(OUT, f"trace_k{k_max}.txt")
    env = base_env.copy()
    env["SPEC_TIMING_FILE"] = trace_coding
    port = 8098
    cmd = [
        f"{server_dir}/llama-server", "-m", model, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-dflash2", "-md", dflash, "--spec-draft-n-max", str(k_max),
    ]
    log_f = open(os.path.join(OUT, f"srv_k{k_max}.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        assert pb.wait_health(port, 150), f"health failed for K={k_max}"
        # Warmup once
        pb.post_completion(port, PROMPTS["coding"], n_predict=16)
        for wl, prompt in PROMPTS.items():
            r = pb.post_completion(port, prompt, n_predict=320)
            tim = r.get("timings", {})
            content = r.get("content", "")
            sha = hashlib.sha256(content.encode()).hexdigest()[:16]
            pn = tim.get("predicted_n", 0)
            dn = tim.get("draft_n", 0)
            da = tim.get("draft_n_accepted", 0)
            tps = round(tim.get("predicted_per_second", 0.0), 2)
            steps = max(1, dn // k_max) if dn > 0 else 1
            ea = round(1.0 + da / steps, 3)
            ar = round(100.0 * da / max(1, dn), 1)
            ms_step = round(tim.get("predicted_ms", 0.0) / steps, 3)
            results[str(k_max)][wl] = {
                "tok_s": tps, "pred_n": pn, "draft_n": dn, "draft_acc": da,
                "E_A": ea, "acc_pct": ar, "ms_per_step_est": ms_step, "sha256": sha,
            }
            print(f"K={k_max} {wl:10s}: {tps:6.2f} t/s | E[A]={ea:5.3f} (acc={da:3d}/{dn:3d} {ar:4.1f}%) | ~{ms_step:6.3f} ms/step | sha={sha}", flush=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except: proc.kill()
        log_f.close()
    # Parse coding trace (first main run) — note trace has all 3 runs, parse_trace uses last prefill, so report tool_call/coding cleanly
    avg_tps = round(sum(results[str(k_max)][w]["tok_s"] for w in PROMPTS) / len(PROMPTS), 2)
    results[str(k_max)]["mean_tok_s"] = avg_tps
    print(f"==> K={k_max} MEAN across 3 workloads: {avg_tps:.2f} t/s\n", flush=True)

with open(os.path.join(OUT, "ksweep_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved ksweep_results.json")
