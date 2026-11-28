#!/usr/bin/env python3
"""End-to-end Wave 9 benchmark (--spec-draft-n-max 7, cols=7|8) across 10K, 64K, and 128K vs saved Wave 8B (n_max=4)."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_128k
import bench_rdna3
import bench_wave7
import verify_wave7


def run_one_nmax(name: str, ctx: int, ubatch: int, nmax: int, extra_env: dict, prompts: tuple, n_predict: int, port: int = 18089):
    p_code, p_copy, p_tail = prompts
    env = os.environ.copy()
    bdir = bench_rdna3.BUILD_BIN
    env["LD_LIBRARY_PATH"] = str(bdir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    env.update(verify_wave7.WAVE6_ENV)
    env.update(extra_env)

    cmd = [
        str(bdir / "llama-server"),
        "-m", str(bench_rdna3.MODEL),
        "--device", "ROCm0", "-ngl", "all", "--fit", "off",
        "-c", str(ctx), "-np", "1", "-b", "512", "-ub", str(ubatch),
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--load-mode", "none", "--cache-ram", "0", "--cache-prompt", "--ctx-checkpoints", "8",
        "-md", str(bench_rdna3.DRAFT), "--spec-type", "draft-dflash",
        "--spec-draft-type-k", "q5_0", "--spec-draft-type-v", "q4_0",
        "--spec-draft-device", "ROCm0", "--spec-draft-ngl", "all",
        "--spec-draft-n-max", str(nmax), "--spec-draft-n-min", "0", "--spec-draft-p-min", "0",
        "--no-spec-draft-backend-sampling",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    vram_peak = 0.0
    try:
        bench_128k.wait_health(port, proc)
        _ = bench_rdna3.query(port, "Hello", 8, cache_prompt=False)
        out = {}
        for k, pr in [("cold_code", p_code), ("cached_copy", p_copy), ("tail_code", p_tail)]:
            r = bench_rdna3.query(port, pr, n_predict, cache_prompt=True)
            vram_peak = max(vram_peak, bench_128k.read_vram_gib())
            t = r["timings"]
            out[k] = {
                "prompt_n": t["prompt_n"],
                "prompt_ms": t["prompt_ms"],
                "prompt_tps": t["prompt_per_second"],
                "pred_n": t["predicted_n"],
                "pred_tps": t["predicted_per_second"],
                "draft_acc": t.get("draft_n_accepted", 0),
                "draft_n": t.get("draft_n", 0),
                "sha256": hashlib.sha256(r.get("content", "").encode()).hexdigest()[:16],
            }
        out["vram_gib"] = round(vram_peak, 2)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        time.sleep(1.5)


def main():
    p10  = bench_wave7.build_window_prompts(32000, 1450)
    p64  = bench_wave7.build_window_prompts(185000, 1450)
    p128 = bench_wave7.build_window_prompts(372187, 980)

    w9_exact = {
        "GGML_RDNA3_ATTN_V7": "1",
        "GGML_RDNA3_PREFILL_TAIL": "1",
        "GGML_RDNA3_IQ3_PANEL": "1",
        "GGML_RDNA3_SWIGLU_EXT": "1",
        "GGML_RDNA3_PANEL_OPT": "2",
    }
    w9_full = {
        **w9_exact,
        "GGML_RDNA3_ATTN_V7": "5",
        "GGML_RDNA3_GDN_SCAN": "1",
    }

    prev8b = json.loads(Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave8b_results.json").read_text())
    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave9_results.json")
    results = {"10k": {}, "64k": {}, "128k": {}}

    for wname, ctx, ub, prompts in [
        ("10k",  65536, 512, p10),
        ("64k",  65536, 512, p64),
        ("128k", 131072, 256, p128),
    ]:
        print(f"\n=== {wname.upper()} Context (-c {ctx} -ub {ub}, n_predict=384) ===", flush=True)
        for pname in ["wave8b_exact", "wave8b_full"]:
            if pname in prev8b.get(wname, {}):
                d = prev8b[wname][pname]
                c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
                print(
                    f"  [saved n4] {pname:12s} | VRAM={d['vram_gib']:5.2f} "
                    f"| code1={c['pred_tps']:6.2f} ({c['draft_acc']}/{c['draft_n']}) [{c['sha256']}] "
                    f"| copy={cp['pred_tps']:6.2f} ({cp['draft_acc']}/{cp['draft_n']}) [{cp['sha256']}] "
                    f"| code2={tl['pred_tps']:6.2f} ({tl['draft_acc']}/{tl['draft_n']}) [{tl['sha256']}]",
                    flush=True,
                )
        for cname, env in [("wave9_n7_exact", w9_exact), ("wave9_n7_full", w9_full)]:
            t0 = time.monotonic()
            d = run_one_nmax(cname, ctx, ub, 7, env, prompts, 384, port=18089)
            dt = time.monotonic() - t0
            results[wname][cname] = d
            out_path.write_text(json.dumps(results, indent=2))
            c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
            print(
                f"  [new   n7] {cname:14s} | VRAM={d['vram_gib']:5.2f} "
                f"| code1={c['pred_tps']:6.2f} ({c['draft_acc']}/{c['draft_n']}) [{c['sha256']}] "
                f"| copy={cp['pred_tps']:6.2f} ({cp['draft_acc']}/{cp['draft_n']}) [{cp['sha256']}] "
                f"| code2={tl['pred_tps']:6.2f} ({tl['draft_acc']}/{tl['draft_n']}) [{tl['sha256']}] ({dt:5.1f}s)",
                flush=True,
            )

    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
