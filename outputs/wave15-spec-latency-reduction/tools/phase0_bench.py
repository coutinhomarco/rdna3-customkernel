#!/usr/bin/env python3
"""Phase 0: Unprofiled 7-phase ground-truth timing across Configs A-D."""
import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

CODING_PROMPT = (
    "<|im_start|>user\nWrite a clean, idiomatic C++20 lock-free ring buffer "
    "(SPSC) with power-of-two capacity, acquire/release memory ordering, and "
    "a brief benchmark main().<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
)


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def med(vals):
    return statistics.median(vals) if vals else 0.0


def wait_health(port, timeout=180):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def post_completion(port, prompt, n_predict=320):
    url = f"http://127.0.0.1:{port}/completion"
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "slot_id": 0,
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def parse_kv(line):
    parts = line.strip().split()
    if not parts:
        return None, {}
    tag = parts[0]
    kv = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k] = v
    return tag, kv


def parse_trace(trace_path):
    """Parse Phase 0 trace into steady-state decode cycles."""
    events = []
    gpu_events = []
    with open(trace_path) as f:
        for line in f:
            tag, kv = parse_kv(line)
            if not tag:
                continue
            if tag == "GPU_GRAPH":
                gpu_events.append(kv)
            else:
                events.append((tag, kv))

    # Index GPU_GRAPH events by t0 (host launch timestamp) for matching to UBATCH
    gpu_by_t0 = sorted(gpu_events, key=lambda g: int(g["t0"]))

    # Split into cycles starting at SRV_TGT_BEG with out=1 and n<=8 (decode steps, not prefill)
    # Note: the warmup run (n_predict=16) precedes the main 320-token run.
    # Find the second prefill (n > 8) and take all decode cycles after it!
    prefill_indices = [i for i, (t, kv) in enumerate(events) if t == "SRV_TGT_BEG" and int(kv.get("n", "0")) > 8]
    start_idx = prefill_indices[-1] + 1 if len(prefill_indices) >= 2 else (prefill_indices[0] + 1 if prefill_indices else 0)

    cycles = []
    cur = None
    for tag, kv in events[start_idx:]:
        if tag == "SRV_TGT_BEG":
            if cur is not None:
                cur["next_tgt_beg"] = int(kv["t"])
                cycles.append(cur)
            cur = {"tgt_beg": int(kv["t"]), "n_tgt": int(kv["n"]), "out": int(kv["out"]), "ubatches": []}
        elif cur is not None:
            if tag == "SRV_TGT_PROC":
                cur["tgt_proc"] = int(kv["t"])
            elif tag == "SRV_TGT_END":
                cur["tgt_end"] = int(kv["t"])
            elif tag == "SRV_DFT_KV_BEG":
                cur["dft_kv_beg"] = int(kv["t"])
            elif tag == "SRV_DFT_KV_END":
                cur["dft_kv_end"] = int(kv["t"])
            elif tag == "SRV_VERIFY_BEG":
                cur["ver_beg"] = int(kv["t"])
                cur["n_draft"] = int(kv["nd"])
            elif tag == "SRV_VERIFY_END":
                cur["ver_end"] = int(kv["t"])
                cur["n_acc"] = int(kv["na"])
                cur["n_rb"] = int(kv["nr"])
            elif tag == "SRV_DFT_FWD_BEG":
                cur["dft_fwd_beg"] = int(kv["t"])
            elif tag == "SRV_DFT_FWD_END":
                cur["dft_fwd_end"] = int(kv["t"])
            elif tag == "SRV_DFT_POST_END":
                cur["dft_post_end"] = int(kv["t"])
            elif tag == "UBATCH":
                cur["ubatches"].append(kv)
            elif tag == "D2H_LOGITS":
                cur["d2h_logits_bytes"] = int(kv["bytes"])
                cur["d2h_logits_us"] = float(kv["us"])
            elif tag == "D2H_NEXTN":
                cur["d2h_nextn_bytes"] = int(kv["bytes"])
                cur["d2h_nextn_us"] = float(kv["us"])

    # Filter to full steady-state speculative cycles (has TGT, DFT_KV, VERIFY, DFT_FWD, next_tgt_beg)
    full = [
        c for c in cycles
        if all(k in c for k in ("tgt_beg", "tgt_proc", "tgt_end", "dft_kv_beg", "dft_kv_end",
                                "ver_beg", "ver_end", "dft_fwd_beg", "dft_fwd_end", "dft_post_end", "next_tgt_beg"))
        and c["n_tgt"] <= 8
    ]

    # Attach GPU_GRAPH events to each cycle window [tgt_beg, next_tgt_beg)
    gi = 0
    for c in full:
        t_lo = c["tgt_beg"]
        t_hi = c["next_tgt_beg"]
        while gi < len(gpu_by_t0) and int(gpu_by_t0[gi]["t0"]) < t_lo:
            gi += 1
        c["gpu"] = []
        j = gi
        while j < len(gpu_by_t0) and int(gpu_by_t0[j]["t0"]) < t_hi:
            c["gpu"].append(gpu_by_t0[j])
            j += 1

    # Take first 128 steady-state cycles (skip cycle 0 if >128 available)
    if len(full) > 128:
        steady = full[1:129]
    else:
        steady = full

    def ubatch_by_role(c, role):
        for u in c["ubatches"]:
            if u.get("role") == role:
                return u
        return None

    def gpu_for_window(c, t_a, t_b):
        return [g for g in c["gpu"] if t_a <= int(g["t0"]) <= t_b]

    metrics = {k: [] for k in [
        "step_total_ms",
        "t_target_prep_ms",
        "t_target_build_ms",
        "t_target_inp_ms",
        "t_target_exec_wall_ms",
        "t_target_gpu_ms",
        "t_target_sync_ms",
        "t_target_verify_cpu_ms",
        "t_draft_kv_prep_ms",
        "t_draft_kv_build_ms",
        "t_draft_kv_inp_ms",
        "t_draft_kv_host_ms",
        "t_draft_kv_gpu_ms",
        "t_draft_host_gap_ms",
        "t_draft_fwd_prep_ms",
        "t_draft_fwd_build_ms",
        "t_draft_fwd_inp_ms",
        "t_draft_fwd_host_ms",
        "t_draft_fwd_gpu_ms",
        "t_draft_d2h_next_ms",
        "t_other_srv_ms",
    ]}

    graph_stats = {
        "TGT": {"total": 0, "graph_hit": 0, "graph_upd": 0, "eager": 0, "reused": 0, "chunks": [], "nt": {}, "set_s": [], "set_a": [], "cpy_s": [], "cpy_a": []},
        "DFT_KV": {"total": 0, "graph_hit": 0, "graph_upd": 0, "eager": 0, "reused": 0, "chunks": [], "nt": {}, "set_s": [], "set_a": [], "cpy_s": [], "cpy_a": []},
        "DFT_FWD": {"total": 0, "graph_hit": 0, "graph_upd": 0, "eager": 0, "reused": 0, "chunks": [], "nt": {}, "set_s": [], "set_a": [], "cpy_s": [], "cpy_a": []},
    }
    eager_steps = []

    for idx, c in enumerate(steady):
        step_ms = (c["next_tgt_beg"] - c["tgt_beg"]) * 1e-6
        metrics["step_total_ms"].append(step_ms)

        u_tgt = ubatch_by_role(c, "TGT")
        u_kv = ubatch_by_role(c, "DFT_KV")
        u_fwd = ubatch_by_role(c, "DFT_FWD")

        g_tgt = gpu_for_window(c, c["tgt_beg"], c["tgt_end"])
        g_kv = gpu_for_window(c, c["dft_kv_beg"], c["dft_kv_end"])
        g_fwd = gpu_for_window(c, c["dft_fwd_beg"], c["dft_fwd_end"])

        # Target prep = (apply + build + inp) inside process_ubatch + overhead before ubatch
        if u_tgt:
            prep_ms = (float(u_tgt["apply_us"]) + float(u_tgt["build_us"]) + float(u_tgt["inp_us"])) * 1e-3
            metrics["t_target_prep_ms"].append(prep_ms)
            metrics["t_target_build_ms"].append(float(u_tgt["build_us"]) * 1e-3)
            metrics["t_target_inp_ms"].append(float(u_tgt["inp_us"]) * 1e-3)
            # Target exec wall = from after set_inputs to tgt_end
            t_tgt_wall = (c["tgt_end"] - c["tgt_beg"]) * 1e-6 - prep_ms
            metrics["t_target_exec_wall_ms"].append(t_tgt_wall)
            graph_stats["TGT"]["reused"] += int(u_tgt["reused"])
            nt = u_tgt["nt"]
            graph_stats["TGT"]["nt"][nt] = graph_stats["TGT"]["nt"].get(nt, 0) + 1
        metrics["t_target_sync_ms"].append((c["tgt_end"] - c["tgt_proc"]) * 1e-6)
        if g_tgt:
            metrics["t_target_gpu_ms"].append(sum(float(g["gpu_ms"]) for g in g_tgt))

        # Draft KV
        if u_kv:
            kv_prep = (float(u_kv["apply_us"]) + float(u_kv["build_us"]) + float(u_kv["inp_us"])) * 1e-3
            metrics["t_draft_kv_prep_ms"].append(kv_prep)
            metrics["t_draft_kv_build_ms"].append(float(u_kv["build_us"]) * 1e-3)
            metrics["t_draft_kv_inp_ms"].append(float(u_kv["inp_us"]) * 1e-3)
            graph_stats["DFT_KV"]["reused"] += int(u_kv["reused"])
            nt = u_kv["nt"]
            graph_stats["DFT_KV"]["nt"][nt] = graph_stats["DFT_KV"]["nt"].get(nt, 0) + 1
        metrics["t_draft_kv_host_ms"].append((c["dft_kv_end"] - c["dft_kv_beg"]) * 1e-6)
        if g_kv:
            metrics["t_draft_kv_gpu_ms"].append(sum(float(g["gpu_ms"]) for g in g_kv))

        # Gap between Draft KV end and Draft Forward beg (includes verify CPU + server loop)
        metrics["t_target_verify_cpu_ms"].append((c["ver_end"] - c["ver_beg"]) * 1e-6)
        metrics["t_draft_host_gap_ms"].append((c["dft_fwd_beg"] - c["dft_kv_end"]) * 1e-6)

        # Draft Forward
        if u_fwd:
            fwd_prep = (float(u_fwd["apply_us"]) + float(u_fwd["build_us"]) + float(u_fwd["inp_us"])) * 1e-3
            metrics["t_draft_fwd_prep_ms"].append(fwd_prep)
            metrics["t_draft_fwd_build_ms"].append(float(u_fwd["build_us"]) * 1e-3)
            metrics["t_draft_fwd_inp_ms"].append(float(u_fwd["inp_us"]) * 1e-3)
            graph_stats["DFT_FWD"]["reused"] += int(u_fwd["reused"])
            nt = u_fwd["nt"]
            graph_stats["DFT_FWD"]["nt"][nt] = graph_stats["DFT_FWD"]["nt"].get(nt, 0) + 1
        metrics["t_draft_fwd_host_ms"].append((c["dft_fwd_end"] - c["dft_fwd_beg"]) * 1e-6)
        if g_fwd:
            metrics["t_draft_fwd_gpu_ms"].append(sum(float(g["gpu_ms"]) for g in g_fwd))

        # Draft D2H + post + next cycle start
        # Inside dft_fwd_end - dft_fwd_beg is decode() + sync + lattice walk; after dft_fwd_end is seq_rm + batch build
        metrics["t_draft_d2h_next_ms"].append((c["next_tgt_beg"] - c["dft_fwd_end"]) * 1e-6)
        metrics["t_other_srv_ms"].append(
            ((c["dft_kv_beg"] - c["tgt_end"]) + (c["ver_beg"] - c["dft_kv_end"]) + (c["dft_fwd_beg"] - c["ver_end"])) * 1e-6
        )

        # Graph telemetry
        for role, glist, u in [("TGT", g_tgt, u_tgt), ("DFT_KV", g_kv, u_kv), ("DFT_FWD", g_fwd, u_fwd)]:
            st = graph_stats[role]
            for g in glist:
                st["total"] += 1
                ug = int(g["graph"])
                upd = int(g["upd"])
                if ug == 1 and upd == 0:
                    st["graph_hit"] += 1
                elif ug == 1 and upd == 1:
                    st["graph_upd"] += 1
                else:
                    st["eager"] += 1
                    eager_steps.append({
                        "step": idx, "role": role,
                        "nt": u["nt"] if u else "?",
                        "nodes": int(g["nodes"]),
                        "prop": int(g["prop"]),
                        "gpu_ms": float(g["gpu_ms"]),
                        "key": g["key"],
                    })
                st["chunks"].append(int(g["chunks"]))
                st["set_s"].append(int(g["set_s"]))
                st["set_a"].append(int(g["set_a"]))
                st["cpy_s"].append(int(g["cpy_s"]))
                st["cpy_a"].append(int(g["cpy_a"]))

    summary = {
        "n_cycles_total": len(full),
        "n_cycles_analyzed": len(steady),
        "metrics_med_p95": {
            k: {"med": round(med(v), 3), "p95": round(pct(v, 95), 3), "mean": round(statistics.mean(v), 3) if v else 0.0}
            for k, v in metrics.items()
        },
        "graph_stats": {
            role: {
                "total": st["total"],
                "graph_hit": st["graph_hit"],
                "graph_upd": st["graph_upd"],
                "eager": st["eager"],
                "cgraph_reused": st["reused"],
                "chunks_med": med(st["chunks"]),
                "nt_dist": st["nt"],
                "set_sync_med": med(st["set_s"]),
                "set_async_med": med(st["set_a"]),
                "cpy_sync_med": med(st["cpy_s"]),
                "cpy_async_med": med(st["cpy_a"]),
            }
            for role, st in graph_stats.items()
        },
        "eager_steps": eager_steps[:25],
        "eager_total": len(eager_steps),
    }
    return summary


def run_config(name, extra_env, out_dir, port=8094, n_predict=320, copy_audit=False):
    server_dir = os.path.expanduser("~/Projects/llama.cpp-rocm/build/bin")
    model = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
    dflash = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K.gguf")
    trace_path = os.path.join(out_dir, f"trace_{name}.log")
    srv_log = os.path.join(out_dir, f"srv_{name}.log")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = server_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if os.path.exists("/usr/lib/libjemalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2" + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    for k, v in [
        ("GGML_RDNA3_Q8_SMALL_K", "2"),
        ("GGML_RDNA3_FUSE_MMVQ_SCALE", "0"),
        ("GGML_RDNA3_FUSE_SHGATE", "1"),
        ("GGML_RDNA3_FUSE_SHGATE_FULL", "1"),
        ("GGML_RDNA3_ROCBLAS_TUNE", "1"),
        ("GGML_RDNA3_QSA_ROWS", "1"),
        ("GGML_RDNA3_FUSE_MMQ_GLU", "1"),
        ("GGML_RDNA3_MMVQ_MMID_MAX", "8"),
        ("GGML_RDNA3_MULTI_GRAPH", "1"),
        ("GGML_RDNA3_DFLASH2_SKIP_ANCHOR", "1"),
        ("GGML_RDNA3_FUSE_DFLASH2_CONV", "1"),
        ("GGML_RDNA3_MMVQ_B4_WIDE", "1"),
        ("GGML_RDNA3_FUSE_FILL_REPEAT", "1"),
        ("GGML_CUDA_GRAPH_CHUNK_SIZE", "512"),
        ("GGML_RDNA3_DFLASH2_VOCAB_TRIM", "98304"),
    ]:
        env[k] = v
    env.update(extra_env)
    env["SPEC_TIMING_FILE"] = trace_path
    if copy_audit:
        env["SPEC_COPY_AUDIT"] = "1"

    cmd = [
        f"{server_dir}/llama-server",
        "-m", model, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-dflash2", "-md", dflash, "--spec-draft-n-max", "3",
    ]

    log_f = open(srv_log, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        if not wait_health(port, timeout=180):
            raise RuntimeError(f"Server {name} failed health check")
        # Warmup
        post_completion(port, CODING_PROMPT, n_predict=16)
        # Measured run
        t0 = time.monotonic()
        res = post_completion(port, CODING_PROMPT, n_predict=n_predict)
        dt = time.monotonic() - t0
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()

    content = res.get("content", "")
    tim = res.get("timings", {})
    sha = hashlib.sha256(content.encode()).hexdigest()[:16]
    parsed = parse_trace(trace_path) if not copy_audit else {}
    return {
        "name": name,
        "extra_env": extra_env,
        "predicted_n": tim.get("predicted_n", 0),
        "predicted_ms": round(tim.get("predicted_ms", 0.0), 2),
        "tok_s": round(tim.get("predicted_per_second", 0.0), 2),
        "draft_n": tim.get("draft_n", 0),
        "draft_accepted": tim.get("draft_n_accepted", 0),
        "wall_s": round(dt, 3),
        "sha256": sha,
        "trace_path": trace_path,
        "parsed": parsed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-predict", type=int, default=320)
    ap.add_argument("--configs", default="A,B,C,AUDIT")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cfg_map = {
        "A": ("configA_baseline", {}, args.n_predict, False),
        "B": ("configB_sdma0", {"HSA_ENABLE_SDMA": "0"}, args.n_predict, False),
        "C": ("configC_sdma0_dd1", {"HSA_ENABLE_SDMA": "0", "AMD_DIRECT_DISPATCH": "1"}, args.n_predict, False),
        "AUDIT": ("configD_copy_audit", {}, 24, True),
    }

    all_res = {}
    for key in args.configs.split(","):
        key = key.strip()
        if not key:
            continue
        cname, env_ov, npred, ca = cfg_map[key]
        print(f"=== Running {cname} (n_predict={npred}, copy_audit={ca}) ===", flush=True)
        r = run_config(cname, env_ov, args.out_dir, n_predict=npred, copy_audit=ca)
        all_res[key] = r
        print(f"  -> {r['tok_s']} t/s | pred={r['predicted_n']} | acc={r['draft_accepted']}/{r['draft_n']} | sha={r['sha256']}", flush=True)
        if r["parsed"]:
            m = r["parsed"]["metrics_med_p95"]
            print(f"  -> cycles={r['parsed']['n_cycles_analyzed']} | step med={m['step_total_ms']['med']} ms (P95={m['step_total_ms']['p95']} ms)", flush=True)

    out_json = os.path.join(args.out_dir, "phase0_results.json")
    with open(out_json, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
