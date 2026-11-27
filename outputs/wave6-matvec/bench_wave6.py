#!/usr/bin/env python3
"""Counterbalanced A/B/C/C/B/A benchmark: Control vs Wave 5 vs Wave 6 (10K & 54K) + bit-exact check + trace."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3
import verify_wave4
import verify_wave6

WAVE5_ENV = {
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
}

WAVE6_ENV = {
    **WAVE5_ENV,
    "GGML_RDNA3_DECODE_ONCE": "31",
    "GGML_RDNA3_K_PANEL": "1",
    "GGML_RDNA3_PANEL_OPT": "1",
}

def main():
    # 0. Strict 128-token logprob check: Control vs Wave 6
    print("=== 0. Bit-Exact 128-Token Logprob Check (Control vs Wave 6) ===", flush=True)
    _, code_p = bench_rdna3.build_prompt(6000)
    p_ctrl = verify_wave4.start_server(18082, {})
    try:
        bench_rdna3.wait_health(18082)
        res_ctrl = bench_rdna3.query(18082, code_p, 128, cache_prompt=False)
    finally:
        verify_wave4.stop_server(p_ctrl)
    p_w6 = verify_wave4.start_server(18082, WAVE6_ENV)
    try:
        bench_rdna3.wait_health(18082)
        res_w6 = bench_rdna3.query(18082, code_p, 128, cache_prompt=False)
    finally:
        verify_wave4.stop_server(p_w6)
    exact, n, max_d, same, first_diff = verify_wave6.compare_res(res_ctrl, res_w6)
    print(f"  Control vs Wave 6: exact={exact}/{n}, max|dlogp|={max_d:.6f}, content_identical={same}, first_diff={first_diff}", flush=True)
    assert exact == n and max_d == 0.0 and same, f"Bit-exactness failed: exact={exact}/{n} max_d={max_d} same={same}"

    # 1. Counterbalanced 10K Benchmark
    print("\n=== 1. 10K Counterbalanced Benchmark (HIP Graphs ON, n_predict=384) ===", flush=True)
    order = [
        ("control", {}),
        ("wave5", WAVE5_ENV),
        ("wave6", WAVE6_ENV),
        ("wave6", WAVE6_ENV),
        ("wave5", WAVE5_ENV),
        ("control", {}),
    ]
    res10k = []
    for idx, (name, envs) in enumerate(order, 1):
        d = bench_rdna3.run_trial(bench_rdna3.BUILD_BIN, 18080, 65536, 512, envs, 32000, 384)
        d["name"] = name
        d["run"] = idx
        res10k.append(d)
        c, cc, cd = d["cold_copy"], d["cached_copy"], d["cached_code"]
        print(
            f"[{idx}/6] {name:8s} | prefill={c['prompt_tps']:7.2f} "
            f"| cold_copy={c['pred_tps']:6.2f} [{c['sha256']}] "
            f"| copy={cc['pred_tps']:6.2f} [{cc['sha256']}] "
            f"| code={cd['pred_tps']:6.2f} [{cd['sha256']}]",
            flush=True,
        )

    print("\n--- 10K Paired Means ---", flush=True)
    means = {}
    for name in ("control", "wave5", "wave6"):
        rows = [r for r in res10k if r["name"] == name]
        means[name] = {
            k: sum(r[k]["pred_tps"] for r in rows) / len(rows)
            for k in ("cold_copy", "cached_copy", "cached_code")
        }
        means[name]["prefill"] = sum(r["cold_copy"]["prompt_tps"] for r in rows) / len(rows)
    base = means["control"]
    w5   = means["wave5"]
    for name in ("control", "wave5", "wave6"):
        m = means[name]
        print(
            f"  {name:8s} | prefill={m['prefill']:7.2f} "
            f"| cold_copy={m['cold_copy']:6.2f} ({(m['cold_copy']/base['cold_copy']-1)*100:+5.2f}%) "
            f"| copy={m['cached_copy']:6.2f} ({(m['cached_copy']/base['cached_copy']-1)*100:+5.2f}%) "
            f"| code={m['cached_code']:6.2f} ({(m['cached_code']/base['cached_code']-1)*100:+5.2f}%)",
            flush=True,
        )
    print(
        f"  w6 vs w5 | prefill={(means['wave6']['prefill']/w5['prefill']-1)*100:+5.2f}% "
        f"| cold_copy={(means['wave6']['cold_copy']/w5['cold_copy']-1)*100:+5.2f}% "
        f"| copy={(means['wave6']['cached_copy']/w5['cached_copy']-1)*100:+5.2f}% "
        f"| code={(means['wave6']['cached_code']/w5['cached_code']-1)*100:+5.2f}%",
        flush=True,
    )

    # 2. 54K Paired Benchmark
    print("\n=== 2. 54K Paired Benchmark (HIP Graphs ON, n_predict=384) ===", flush=True)
    src = ""
    for fn in ["ggml-cuda.cu", "mmq.cuh", "mmvq.cu", "fattn-tile.cuh"]:
        src += Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/" + fn).read_text() + "\n"
    chunk = src[:185000]
    snip = chunk[4000:6600]
    def bp54(_):
        fence = "`" * 3
        copy_p = (
            f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{chunk}\n{fence}\n\n"
            f"Repeat the following exact block verbatim, starting immediately with the first character and no commentary:\n{fence}cpp\n{snip[:120]}"
        )
        code_p = (
            f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{chunk}\n{fence}\n\n"
            "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder with unit tests. Clean code only."
        )
        return copy_p, code_p
    bench_rdna3.build_prompt = bp54

    res54k = []
    for name, envs in [("control-54k", {}), ("wave5-54k", WAVE5_ENV), ("wave6-54k", WAVE6_ENV)]:
        d = bench_rdna3.run_trial(bench_rdna3.BUILD_BIN, 18080, 65536, 512, envs, 0, 384)
        d["name"] = name
        res54k.append(d)
        c, cc, cd = d["cold_copy"], d["cached_copy"], d["cached_code"]
        print(
            f"  {name:12s} | prompt_n={c['prompt_n']} prefill={c['prompt_tps']:7.2f} "
            f"| cold_copy={c['pred_tps']:6.2f} [{c['sha256']}] "
            f"| copy={cc['pred_tps']:6.2f} [{cc['sha256']}] "
            f"| code={cd['pred_tps']:6.2f} (n={cd['pred_n']}) [{cd['sha256']}]",
            flush=True,
        )

    # 3. Clean Wave 6 HIP trace
    print("\n=== 3. Capturing Clean Wave 6 HIP Trace ===", flush=True)
    tp = "/tmp/rdna-wave6-final-trace.txt"
    if os.path.exists(tp):
        os.remove(tp)
    verify_wave6.run_one("wave6_trace", {
        "GGML_RDNA3_DECODE_ONCE": "31",
        "GGML_RDNA3_K_PANEL": "1",
        "GGML_RDNA3_PANEL_OPT": "1",
    }, "Write a short Python function to compute Fibonacci numbers iteratively.", n_predict=32, trace_file=tp)

    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave6_results.json")
    out_path.write_text(json.dumps({
        "bit_exact_check": {"exact": exact, "n": n, "max_dlogp": max_d, "content_identical": same},
        "bench_10k": res10k,
        "means_10k": means,
        "bench_54k": res54k,
    }, indent=2))
    print(f"\nSaved to {out_path}", flush=True)

if __name__ == "__main__":
    main()
