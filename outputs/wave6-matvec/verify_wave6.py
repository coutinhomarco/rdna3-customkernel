#!/usr/bin/env python3
"""Verify Wave 6 decode-once kernels bit-exactness and speed per quant type."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3
import verify_wave4

WAVE5_ENV = {
    **verify_wave4.WAVE4_ENV,
    "GGML_RDNA3_GDN_STATE": "1",
    "GGML_RDNA3_CONV_SUPER": "1",
    "GGML_RDNA3_QK_FUSE": "1",
}

def compare_res(ref, cand):
    p0 = ref.get("completion_probabilities", [])
    p1 = cand.get("completion_probabilities", [])
    n = min(len(p0), len(p1))
    exact = 0
    max_d = 0.0
    first_diff = None
    for idx in range(n):
        t0, t1 = p0[idx], p1[idx]
        if t0.get("id") == t1.get("id"):
            exact += 1
        elif first_diff is None:
            first_diff = (idx, t0.get("id"), t1.get("id"), t0.get("logprob"), t1.get("logprob"))
        d = abs(float(t0.get("logprob", 0.0)) - float(t1.get("logprob", 0.0)))
        if d > max_d:
            max_d = d
    same = (ref.get("content") == cand.get("content"))
    return exact, n, max_d, same, first_diff

def run_one(name, extra_env, prompt, n_predict=128, trace_file=None, port=18082):
    env = {**WAVE5_ENV, **extra_env}
    if trace_file:
        gate = "/tmp/rdna-gate"
        if os.path.exists(gate):
            os.remove(gate)
        env["PROFILE_FILE"] = trace_file
        env["PROFILE_GATE"] = gate
    proc = verify_wave4.start_server(port, env, trace_file=trace_file)
    try:
        bench_rdna3.wait_health(port)
        if trace_file:
            # warm up 1 request, then gate on
            _ = bench_rdna3.query(port, "hi", 4, cache_prompt=False)
            Path("/tmp/rdna-gate").write_text("1\n")
        res = bench_rdna3.query(port, prompt, n_predict, cache_prompt=False)
        if trace_file and os.path.exists("/tmp/rdna-gate"):
            os.remove("/tmp/rdna-gate")
        t = res.get("timings", {})
        print(f"  {name:18s}: pred_n={t.get('predicted_n')} tps={t.get('predicted_per_second', 0):.2f} "
              f"draft={t.get('draft_n_accepted')}/{t.get('draft_n')}", flush=True)
        return res
    finally:
        verify_wave4.stop_server(proc)

def main():
    args = sys.argv[1:]
    copy_p, code_p = bench_rdna3.build_prompt(6000)

    if args and args[0] == "trace":
        mask = args[1] if len(args) > 1 else "31"
        trace_path = args[2] if len(args) > 2 else "/tmp/rdna-wave6b-trace.txt"
        if os.path.exists(trace_path):
            os.remove(trace_path)
        run_one(f"trace(m={mask})", {"GGML_RDNA3_DECODE_ONCE": mask},
                "Write a short Python function to compute Fibonacci numbers iteratively.",
                n_predict=32, trace_file=trace_path)
        return

    configs = []
    if args:
        for spec in args:
            # format: name:KEY=VAL,KEY2=VAL2
            name, kvs = spec.split(":", 1)
            d = {}
            if kvs:
                for kv in kvs.split(","):
                    k, v = kv.split("=", 1)
                    d[k] = v
            configs.append((name, d))
    else:
        configs = [
            ("q4k(1)",     {"GGML_RDNA3_DECODE_ONCE": "1"}),
            ("q5k(2)",     {"GGML_RDNA3_DECODE_ONCE": "2"}),
            ("q6k(4)",     {"GGML_RDNA3_DECODE_ONCE": "4"}),
            ("iq3s(8)",    {"GGML_RDNA3_DECODE_ONCE": "8"}),
            ("iq3xxs(16)", {"GGML_RDNA3_DECODE_ONCE": "16"}),
            ("all(31)",    {"GGML_RDNA3_DECODE_ONCE": "31"}),
        ]

    print("=== Reference: Wave 5 ===", flush=True)
    ref = run_one("wave5", {}, code_p, n_predict=128)
    print("\n=== Candidates vs Wave 5 ===", flush=True)
    for name, extra in configs:
        res = run_one(name, extra, code_p, n_predict=128)
        exact, n, max_d, same, first_diff = compare_res(ref, res)
        status = "BIT-EXACT" if (exact == n and max_d == 0.0 and same) else f"DIFF(exact={exact}/{n}, max_d={max_d:.6f}, first={first_diff})"
        print(f"    -> {name:18s}: {status}", flush=True)

if __name__ == "__main__":
    main()
