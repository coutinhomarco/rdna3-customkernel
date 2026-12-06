#!/usr/bin/env python3
"""Wave 16 Two-Tier Verification Harness (VGPR/LDS Audit + Tier-1 HCC Trace + Tier-2 Unprofiled A/B)."""
import argparse, json, os, re, shutil, signal, subprocess, sys, time, urllib.request
from collections import defaultdict

sys.path.insert(0, "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/scratch/spec_opt")
import phase0_bench as pb

SERVER_DIR = os.path.expanduser("~/Projects/llama.cpp-rocm/build/bin")
MODEL = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
DFLASH = os.path.expanduser("~/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q6_K.gguf")
PROMPT = pb.CODING_PROMPT

W15_BASE_ENV = {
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
}


def audit_vgpr(pattern):
    """Extract .vgpr_count, .sgpr_count, .group_segment_fixed_size (LDS), .private_segment_fixed_size (spill) from hip fatbin."""
    so = os.path.join(SERVER_DIR, "libggml-hip.so")
    tmp_co = "/tmp/w16_gfx1100.co"
    # Unbundle gfx1100 code object from libggml-hip.so (.hip_fatbin) via llvm-objcopy + clang-offload-bundler
    tmp_fb = "/tmp/w16_fatbin.bin"
    subprocess.check_call(["/opt/rocm/llvm/bin/llvm-objcopy", "--dump-section", f".hip_fatbin={tmp_fb}", so, "/dev/null"])
    # Parse __CLANG_OFFLOAD_BUNDLE__ blobs directly and run llvm-readobj --notes on each ELF
    data = open(tmp_fb, "rb").read()
    rx = re.compile(pattern)
    hits = []
    pos = 0
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        # Find next ELF or end
        nxt = data.find(b"__CLANG_OFFLOAD_BUNDLE__", idx + 4)
        blob = data[idx:nxt] if nxt > 0 else data[idx:]
        pos = idx + 4
        if len(blob) < 256:
            continue
        open(tmp_co, "wb").write(blob)
        try:
            out = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readobj", "--notes", tmp_co], text=True, stderr=subprocess.DEVNULL, errors="replace")
        except Exception:
            continue
        cur = {}
        for line in out.splitlines():
            s = line.strip()
            if ".name:" in s:
                if cur.get("name") and rx.search(cur["name"]):
                    hits.append(cur)
                cur = {"name": s.split(".name:", 1)[1].strip().strip("'\"")}
            elif cur:
                for field in (".vgpr_count", ".sgpr_count", ".group_segment_fixed_size", ".private_segment_fixed_size", ".vgpr_spill_count"):
                    if s.startswith(field + ":"):
                        cur[field] = int(s.split(":", 1)[1].strip())
        if cur.get("name") and rx.search(cur["name"]):
            hits.append(cur)
    print(f"\n=== VGPR / LDS / Spill Audit (pattern={pattern}) ===")
    for h in hits:
        print(f"  {h['name'][:78]:78s} VGPR={h.get('.vgpr_count',-1):3d} SGPR={h.get('.sgpr_count',-1):3d} LDS={h.get('.group_segment_fixed_size',0):5d}B spill={h.get('.private_segment_fixed_size',0):4d}B")
    return hits


def short_kname(n):
    n = n.replace(".kd", "")
    if "mul_mat_vec_q_moe" in n: return "mul_mat_vec_q_moe"
    if "mul_mat_vec_q" in n: return "mul_mat_vec_q"
    if "mul_mat_q_few_wmma" in n: return "mul_mat_q_few_wmma"
    if "mul_mat_q" in n: return "mul_mat_q"
    if "flash_attn_ext" in n: return "flash_attn_ext"
    if "gated_delta_net" in n: return "gated_delta_net"
    if "Cijk_" in n: return "rocblas_gemm"
    if "Copy" in n or "Memcpy" in n or "Fill" in n: return n.split()[0]
    m = re.match(r"^([^(<]+)", n)
    return m.group(1).strip() if m else n[:45]


def run_hcc_trace(out_dir, extra_env, port=8105):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = SERVER_DIR + ":/opt/rocm/lib:/opt/rocm/lib/roctracer" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["HSA_TOOLS_LIB"] = "/opt/rocm/lib/roctracer/libroctracer_tool.so"
    env["ROCTRACER_PLUGIN_LIB"] = "libfile_plugin.so"
    env["ROCTRACER_DOMAIN"] = "hip"
    env["ROCP_OUTPUT_DIR"] = out_dir
    env["ROCTRACER_BUFFER_SIZE"] = "16777216"
    env.update(W15_BASE_ENV)
    env.update(extra_env)
    cmd = [
        f"{SERVER_DIR}/llama-server", "-m", MODEL, "--device", "ROCm0", "-ngl", "99", "--fit", "off",
        "-c", "8192", "-np", "1", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8",
        "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0", "--lazy-mode", "off", "--cache-ram", "0", "--no-warmup",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-dflash2", "-md", DFLASH, "--spec-draft-n-max", "3",
    ]
    log_f = open(os.path.join(out_dir, "srv.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        assert pb.wait_health(port, 120), "health failed"
        pb.post_completion(port, PROMPT, n_predict=16)
        pb.post_completion(port, PROMPT, n_predict=32)
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except: proc.kill()
        log_f.close()

    hcc_files = [f for f in os.listdir(out_dir) if f.endswith("_hcc_ops_trace.txt")]
    assert hcc_files, "no hcc_ops_trace.txt"
    ops = []
    with open(os.path.join(out_dir, hcc_files[0])) as f:
        for line in f:
            m = re.match(r"^(\d+):(\d+)\s+(\d+):(\d+)\s+(.+?):(\d+):(\d+)$", line.strip())
            if m:
                ops.append((int(m.group(1)), int(m.group(2)), int(m.group(4)), m.group(5)))
    argmax_idx = [i for i, o in enumerate(ops) if "argmax_f32_final" in o[3]]
    n_cyc = min(5, len(argmax_idx) - 1)
    win = ops[argmax_idx[-n_cyc - 1] + 1 : argmax_idx[-1] + 1]
    by_q = defaultdict(list)
    by_k = defaultdict(lambda: [0, 0])
    by_qk = defaultdict(lambda: defaultdict(int))
    for o in win:
        by_q[o[2]].append(o)
        k = short_kname(o[3])
        by_k[k][0] += 1
        by_k[k][1] += (o[1] - o[0])
        by_qk[o[2]][k] += 1
    tot_ops = len(win) / n_cyc
    tgt_ops = len(by_q[1]) / n_cyc
    dft_ops = len(by_q[2]) / n_cyc
    act_ms = sum(o[1] - o[0] for o in win) / 1e6 / n_cyc
    print(f"\n=== Tier-1 HCC Trace ({n_cyc} steady cycles) ===")
    print(f"Total ops/cyc: {tot_ops:.1f} (TGT q=1: {tgt_ops:.1f}, DFT q=2: {dft_ops:.1f}) | Active GPU: {act_ms:.3f} ms")
    # Print draft breakdown (split KV vs FWD by >200us gap in last single cycle)
    one = ops[argmax_idx[-2] + 1 : argmax_idx[-1] + 1]
    dft_one = [o for o in one if o[2] == 2]
    print(f"Single-cycle DFT q=2 ops: {len(dft_one)}")
    # Print selected counts on q=2 and q=1
    print("q=2 (DFT) kernel counts/cyc:")
    for k, c in sorted(by_qk[2].items(), key=lambda x: -x[1])[:20]:
        print(f"  {k:40s} {c/n_cyc:5.1f}")
    return {"tot_ops": tot_ops, "tgt_ops": tgt_ops, "dft_ops": dft_ops, "act_ms": act_ms, "by_k": {k: [v[0]/n_cyc, round(v[1]/1e6/n_cyc, 4)] for k, v in by_k.items()}}


def run_ab(out_dir, configs):
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    print("\n=== Tier-2 Unprofiled A/B Benchmark (320-token coding) ===")
    for name, extra_env in configs:
        env = dict(W15_BASE_ENV)
        env.update(extra_env)
        r = pb.run_config(name, env, out_dir, n_predict=320)
        results[name] = r
        m = r["parsed"]["metrics_med_p95"]
        eager = len(r["parsed"].get("eager_steps", []))
        # Count prop=1 / upd=1 rebuilds in trace
        rebuilds = 0
        with open(r["trace_path"]) as tf:
            for line in tf:
                if line.startswith("GPU_GRAPH") and "prop=1" in line and "upd=1" in line:
                    rebuilds += 1
        print(
            f"{name:18s}: {r['tok_s']:6.2f} t/s | step={m['step_total_ms']['med']:6.3f}/{m['step_total_ms']['p95']:6.3f} ms | "
            f"tgt={m['t_target_gpu_ms']['med']:6.3f} kv={m['t_draft_kv_gpu_ms']['med']:5.3f} fwd={m['t_draft_fwd_gpu_ms']['med']:5.3f} | "
            f"ver={m['t_target_verify_cpu_ms']['med']:5.3f} gap={m['t_draft_host_gap_ms']['med']:5.3f} srv_p95={m['t_other_srv_ms']['p95']:5.3f} | "
            f"acc={r['draft_accepted']}/{r['draft_n']} | sha={r['sha256']} | eager={eager} reb={rebuilds}",
            flush=True,
        )
    with open(os.path.join(out_dir, "ab_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vgpr-pattern", default="")
    ap.add_argument("--hcc-env", default="")
    ap.add_argument("--ab", action="append", default=[], help="name:K1=V1,K2=V2")
    args = ap.parse_args()
    if args.vgpr_pattern:
        audit_vgpr(args.vgpr_pattern)
    if args.hcc_env != "":
        env_d = dict(kv.split("=", 1) for kv in args.hcc_env.split(",") if "=" in kv)
        run_hcc_trace(os.path.join(args.out_dir, "hcc_trace"), env_d)
    if args.ab:
        cfgs = []
        for item in args.ab:
            nm, rest = item.split(":", 1)
            ed = dict(kv.split("=", 1) for kv in rest.split(",") if "=" in kv)
            cfgs.append((nm, ed))
        run_ab(args.out_dir, cfgs)
