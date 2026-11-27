#!/usr/bin/env python3
"""Measure pure stock upstream llama.cpp (Vulkan AND HIP, zero custom kernels) vs Wave 6 at 10K & 54K."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3

STOCK_VULKAN_BIN = Path("/home/marco/Projects/llama.cpp/build-vulkan-current/bin")
WAVE6_BIN        = Path("/home/marco/Projects/llama-rdna3-work/build-hip/bin")

STOCK_HIP_ENV = {
    "GGML_RDNA3_PROJECTION": "0",
    "GGML_RDNA3_IQ4_PANEL": "0",
    "GGML_RDNA3_DECODE": "0",
    "GGML_RDNA3_REUSE": "0",
    "GGML_RDNA3_SWIGLU": "0",
    "GGML_RDNA3_MERGE": "0",
    "GGML_RDNA3_PREFILL": "0",
    "GGML_RDNA3_TUNED_PREFILL": "0",
    "GGML_RDNA3_CONV_CONCAT": "0",
    "GGML_RDNA3_RMS_WAVE": "0",
    "GGML_RDNA3_SOFTPLUS_GATE": "0",
    "GGML_RDNA3_SCORE": "0",
    "LLAMA_SHARE_RS_SLOTS": "0",
    "GGML_RDNA3_ACT_CACHE": "0",
    "GGML_RDNA3_ADD_RMS": "0",
    "GGML_RDNA3_CONV_NORM": "0",
    "GGML_RDNA3_GDN_AB": "0",
    "GGML_RDNA3_GLU_Q8": "0",
    "GGML_RDNA3_GDN_OUT": "0",
    "GGML_RDNA3_ATTN_FUSE": "0",
    "GGML_RDNA3_ROWWAVE_EXT": "0",
    "GGML_RDNA3_GDN_STATE": "0",
    "GGML_RDNA3_CONV_SUPER": "0",
    "GGML_RDNA3_QK_FUSE": "0",
    "GGML_RDNA3_DECODE_ONCE": "0",
    "GGML_RDNA3_K_PANEL": "0",
    "GGML_RDNA3_PANEL_OPT": "0",
}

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
}

def run_server_trial(bin_dir: Path, device: str, env_override: dict, copy_p: str, code_p: str, n_predict: int = 384, port: int = 18080):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if device == "ROCm0":
        env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2" + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    env.update(env_override)
    cmd = [
        str(bin_dir / "llama-server"),
        "-m", str(bench_rdna3.MODEL),
        "--device", device, "-ngl", "all", "--fit", "off",
        "-c", "65536", "-np", "1", "-b", "512", "-ub", "512",
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--load-mode", "none", "--cache-ram", "0", "--cache-prompt", "--ctx-checkpoints", "8",
        "-md", str(bench_rdna3.DRAFT), "--spec-type", "draft-dflash",
        "--spec-draft-type-k", "q5_0", "--spec-draft-type-v", "q4_0",
        "--spec-draft-device", device, "--spec-draft-ngl", "all",
        "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0",
        "--no-spec-draft-backend-sampling",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        bench_rdna3.wait_health(port)
        _ = bench_rdna3.query(port, "Hello", 16, cache_prompt=False)
        r_copy = bench_rdna3.query(port, copy_p, n_predict, cache_prompt=True)
        r_copy2 = bench_rdna3.query(port, copy_p + " ", n_predict, cache_prompt=True)
        r_code = bench_rdna3.query(port, code_p, n_predict, cache_prompt=True)
        def summ(res):
            t = res.get("timings", {})
            txt = res.get("content", "")
            return {
                "prompt_n": t.get("prompt_n", 0),
                "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
                "pred_n": t.get("predicted_n", 0),
                "pred_tps": round(t.get("predicted_per_second", 0.0), 2),
                "draft_acc": t.get("draft_n_accepted", 0),
                "draft_n": t.get("draft_n", 0),
                "sha256": hashlib.sha256(txt.encode()).hexdigest()[:16],
            }
        return {"cold_copy": summ(r_copy), "cached_copy": summ(r_copy2), "cached_code": summ(r_code)}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def main():
    copy10, code10 = bench_rdna3.build_prompt(32000)

    src = ""
    for fn in ["ggml-cuda.cu", "mmq.cuh", "mmvq.cu", "fattn-tile.cuh"]:
        src += Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/" + fn).read_text() + "\n"
    chunk = src[:185000]
    snip = chunk[4000:6600]
    fence = "`" * 3
    copy54 = (
        f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{chunk}\n{fence}\n\n"
        f"Repeat the following exact block verbatim, starting immediately with the first character and no commentary:\n{fence}cpp\n{snip[:120]}"
    )
    code54 = (
        f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{chunk}\n{fence}\n\n"
        "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder with unit tests. Clean code only."
    )

    configs = [
        ("stock_vulkan", STOCK_VULKAN_BIN, "Vulkan0", {}),
        ("stock_hip",    WAVE6_BIN,        "ROCm0",   STOCK_HIP_ENV),
        ("wave6_hip",    WAVE6_BIN,        "ROCm0",   WAVE6_ENV),
    ]

    results = {"10k": {}, "54k": {}}
    print("=== 10K Context (-c 65536 -ub 512, n_predict=384) ===", flush=True)
    for name, bdir, dev, env in configs:
        d = run_server_trial(bdir, dev, env, copy10, code10, 384)
        results["10k"][name] = d
        c, cc, cd = d["cold_copy"], d["cached_copy"], d["cached_code"]
        print(
            f"  {name:14s} | prefill={c['prompt_tps']:7.2f} "
            f"| cold_copy={c['pred_tps']:6.2f} [{c['sha256']}] "
            f"| copy={cc['pred_tps']:6.2f} [{cc['sha256']}] "
            f"| code={cd['pred_tps']:6.2f} [{cd['sha256']}]",
            flush=True,
        )

    print("\n=== 54K Context (-c 65536 -ub 512, n_predict=384) ===", flush=True)
    for name, bdir, dev, env in configs:
        d = run_server_trial(bdir, dev, env, copy54, code54, 384)
        results["54k"][name] = d
        c, cd = d["cold_copy"], d["cached_code"]
        print(
            f"  {name:14s} | prompt_n={c['prompt_n']} prefill={c['prompt_tps']:7.2f} "
            f"| code={cd['pred_tps']:6.2f} (n={cd['pred_n']}) [{cd['sha256']}]",
            flush=True,
        )

    out = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/stock_vs_wave6_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}", flush=True)

if __name__ == "__main__":
    main()
