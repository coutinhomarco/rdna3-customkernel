#!/usr/bin/env python3
"""Verify Wave 7 decode attention (GGML_RDNA3_ATTN_V7=1..4) and prefill tail (GGML_RDNA3_PREFILL_TAIL=1) accuracy."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3
import bench_128k

WAVE6_ENV = {
    "GGML_RDNA3_DECODE": "1",
    "GGML_RDNA3_REUSE": "3",
    "GGML_RDNA3_SWIGLU": "4",
    "GGML_RDNA3_MERGE": "1",
    "GGML_RDNA3_PREFILL": "12",
    "GGML_RDNA3_TUNED_PREFILL": "1",
    "GGML_RDNA3_CONV_CONCAT": "3",
    "GGML_RDNA3_RMS_WAVE": "1",
    "GGML_RDNA3_SOFTPLUS_GATE": "2",
    "LLAMA_SHARE_RS_SLOTS": "1",
    "GGML_RDNA3_ACT_CACHE": "1",
    "GGML_RDNA3_ADD_RMS": "2",
    "GGML_RDNA3_CONV_NORM": "1",
    "GGML_RDNA3_GDN_AB": "1",
    "GGML_RDNA3_GLU_Q8": "1",
    "GGML_RDNA3_GDN_OUT": "1",
    "GGML_RDNA3_ATTN_FUSE": "1",
    "GGML_RDNA3_ROWWAVE_EXT": "1",
    "GGML_RDNA3_GDN_STATE": "1",
    "GGML_RDNA3_CONV_SUPER": "1",
    "GGML_RDNA3_QK_FUSE": "1",
    "GGML_RDNA3_DECODE_ONCE": "31",
    "GGML_RDNA3_K_PANEL": "1",
    "GGML_RDNA3_PANEL_OPT": "1",
    "GGML_RDNA3_SCORE": "5",
}


def run_verify(name: str, extra_env: dict, prompt: str, followup: str, port: int = 18085):
    env = os.environ.copy()
    bdir = bench_rdna3.BUILD_BIN
    env["LD_LIBRARY_PATH"] = str(bdir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    env.update(WAVE6_ENV)
    env.update(extra_env)

    cmd = [
        str(bdir / "llama-server"),
        "-m", str(bench_rdna3.MODEL),
        "--device", "ROCm0", "-ngl", "all", "--fit", "off",
        "-c", "65536", "-np", "1", "-b", "512", "-ub", "512",
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--load-mode", "none", "--cache-ram", "0", "--cache-prompt", "--ctx-checkpoints", "8",
        "-md", str(bench_rdna3.DRAFT), "--spec-type", "draft-dflash",
        "--spec-draft-type-k", "q5_0", "--spec-draft-type-v", "q4_0",
        "--spec-draft-device", "ROCm0", "--spec-draft-ngl", "all",
        "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0",
        "--no-spec-draft-backend-sampling",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        bench_128k.wait_health(port, proc)
        _ = bench_rdna3.query(port, "Hello", 8, cache_prompt=False)
        # 1. Populate ~10K prefix (so k->ne[1] >= 4096 triggers BOTH rdna_decode and bulk_tile!)
        r0 = bench_rdna3.query(port, prompt, 1, cache_prompt=True)
        # 2. Follow-up (~600 tokens = 512 + ~88 partial tail!) + 128-token greedy decode with n_probs=3
        r1 = bench_rdna3.query(port, followup, 128, cache_prompt=True)
        t0, t1 = r0["timings"], r1["timings"]
        print(
            f"  {name:18s} | pf0={t0['prompt_per_second']:6.1f} (n={t0['prompt_n']}) "
            f"| pf1={t1['prompt_per_second']:6.1f} (n={t1['prompt_n']}) "
            f"| dec={t1['predicted_per_second']:6.2f} (n={t1['predicted_n']}, draft={t1['draft_n_accepted']}/{t1['draft_n']})",
            flush=True,
        )
        return r1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        time.sleep(1.0)


def compare(ref, cand):
    p0 = ref.get("completion_probabilities", [])
    p1 = cand.get("completion_probabilities", [])
    n = min(len(p0), len(p1))
    exact = 0
    max_d = 0.0
    first_diff = None
    for i in range(n):
        if p0[i].get("id") == p1[i].get("id"):
            exact += 1
        elif first_diff is None:
            first_diff = (i, p0[i].get("id"), p1[i].get("id"), p0[i].get("logprob"), p1[i].get("logprob"))
        d = abs(float(p0[i].get("logprob", 0.0)) - float(p1[i].get("logprob", 0.0)))
        if d > max_d:
            max_d = d
    return exact, n, max_d, (ref.get("content") == cand.get("content")), first_diff


def main():
    copy_p, _ = bench_rdna3.build_prompt(32000)
    # Trim prefix cleanly so followup appends ~590 tokens (512 + ~78 partial tail!)
    prefix = copy_p[:30000]
    tail_src = Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/mmvq.cu").read_text()[1000:3000]
    followup = (
        prefix
        + f"\n```\nExtra snippet:\n```cpp\n{tail_src}\n```\n\n"
        + "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder with tests. Clean code only.\n```python\n"
    )

    print("=== Wave 7 Numerical Verification (10K prefix + ~600-tok partial-tail follow-up + 128-tok decode) ===", flush=True)
    ref = run_verify("wave6_ref", {}, prefix, followup)
    cands = [
        ("v7=4 (0-ULP exact)", {"GGML_RDNA3_ATTN_V7": "4"}),
        ("v7=2 (d4+expf)",     {"GGML_RDNA3_ATTN_V7": "2"}),
        ("v7=1 (d4+exp2)",     {"GGML_RDNA3_ATTN_V7": "1"}),
        ("v7=3 (d4+ovl+exp2)", {"GGML_RDNA3_ATTN_V7": "3"}),
        ("tail=1 (bulk_tail)", {"GGML_RDNA3_PREFILL_TAIL": "1"}),
        ("v7=1 + tail=1",      {"GGML_RDNA3_ATTN_V7": "1", "GGML_RDNA3_PREFILL_TAIL": "1"}),
        ("v7=4 + tail=1",      {"GGML_RDNA3_ATTN_V7": "4", "GGML_RDNA3_PREFILL_TAIL": "1"}),
    ]
    for name, env in cands:
        res = run_verify(name, env, prefix, followup)
        ex, n, md, same, fd = compare(ref, res)
        tag = "BIT-EXACT" if (ex == n and md == 0.0 and same) else f"exact={ex}/{n} max|dLP|={md:.6f} same={same} first={fd}"
        print(f"    -> {name:18s}: {tag}", flush=True)


if __name__ == "__main__":
    main()
