#!/usr/bin/env python3
"""Fast, deterministic paired A/B benchmark for gfx1100 llama-server builds."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BUILD_BIN = Path("/home/marco/Projects/llama-rdna3-work/build-hip/bin")
MODEL = Path.home() / "llama-benchmarks/models/Qwen3.8-27B-UD-IQ4_XS.gguf"
DRAFT = Path.home() / "llama-benchmarks/models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"

# Build a deterministic ~8K-token code corpus from llama.cpp itself so both prefill & copy are realistic
def build_prompt(target_chars: int = 28000):
    src = Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/mmq.cuh").read_text()
    chunk = src[:target_chars]
    copy_snippet = src[2000:4600]
    copy_prompt = (
        "Below is a C++/CUDA header excerpt.\n\n```cpp\n"
        + chunk
        + "\n```\n\nRepeat the following exact block verbatim, starting immediately with the first character and no commentary:\n```cpp\n"
        + copy_snippet[:120]
    )
    code_prompt = (
        "Below is a C++/CUDA header excerpt.\n\n```cpp\n"
        + chunk
        + "\n```\n\nWrite a complete, standalone Python module implementing a tiled matrix-multiplication "
        "simulator with Q4_K block quantization, dequantization, bank-conflict detection for 32-bank shared memory, "
        "and unit tests. Output clean code only."
    )
    return copy_prompt, code_prompt

def wait_health(port: int, timeout: float = 120.0):
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("Server failed to become healthy")

def query(port: int, prompt: str, n_predict: int, cache_prompt: bool = True):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "n_probs": 3,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300.0) as r:
        return json.loads(r.read().decode())

def run_trial(bin_dir: Path, port: int, ctx_size: int, ubatch: int, extra_env: dict, prompt_chars: int, n_predict: int):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2" + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    env.setdefault("GGML_RDNA3_DECODE", "1")
    env.setdefault("GGML_RDNA3_REUSE", "3")
    env.setdefault("GGML_RDNA3_SWIGLU", "4")
    env.setdefault("GGML_RDNA3_MERGE", "1")
    env.setdefault("GGML_RDNA3_PREFILL", "12")
    env.setdefault("GGML_RDNA3_TUNED_PREFILL", "1")
    env.setdefault("GGML_RDNA3_CONV_CONCAT", "3")
    env.setdefault("GGML_RDNA3_RMS_WAVE", "1")
    env.setdefault("GGML_RDNA3_SOFTPLUS_GATE", "2")
    env.setdefault("LLAMA_SHARE_RS_SLOTS", "1")
    if ctx_size >= 131072:
        env.setdefault("GGML_RDNA3_SCORE", "5")
    env.update(extra_env)

    cmd = [
        str(bin_dir / "llama-server"),
        "-m", str(MODEL),
        "--device", "ROCm0", "-ngl", "all", "--fit", "off",
        "-c", str(ctx_size), "-np", "1", "-b", "512", "-ub", str(ubatch),
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--load-mode", "none", "--cache-ram", "0", "--cache-prompt", "--ctx-checkpoints", "8",
        "-md", str(DRAFT), "--spec-type", "draft-dflash",
        "--spec-draft-type-k", "q5_0", "--spec-draft-type-v", "q4_0",
        "--spec-draft-device", "ROCm0", "--spec-draft-ngl", "all",
        "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0",
        "--no-spec-draft-backend-sampling",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_health(port)
        copy_prompt, code_prompt = build_prompt(prompt_chars)
        # Warmup small request
        _ = query(port, "Hello", 16, cache_prompt=False)
        # 1. Cold prefill + exact-copy decode
        r_copy = query(port, copy_prompt, n_predict, cache_prompt=True)
        # 2. Cached exact-copy repeat (pure decode)
        r_copy2 = query(port, copy_prompt + " ", n_predict, cache_prompt=True)
        # 3. Cached coding decode
        r_code = query(port, code_prompt, n_predict, cache_prompt=True)

        def summarize(res):
            t = res.get("timings", {})
            txt = res.get("content", "")
            return {
                "prompt_n": t.get("prompt_n", 0),
                "cache_n": t.get("cache_n", 0),
                "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
                "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
                "pred_n": t.get("predicted_n", 0),
                "pred_tps": round(t.get("predicted_per_second", 0.0), 2),
                "pred_ms": round(t.get("predicted_ms", 0.0), 1),
                "draft_n": t.get("draft_n", 0),
                "draft_acc": t.get("draft_n_accepted", 0),
                "sha256": hashlib.sha256(txt.encode()).hexdigest()[:16],
            }

        return {
            "env": extra_env,
            "cold_copy": summarize(r_copy),
            "cached_copy": summarize(r_copy2),
            "cached_code": summarize(r_code),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", default=str(BUILD_BIN))
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--prompt-chars", type=int, default=32000)
    ap.add_argument("--n-predict", type=int, default=384)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    extra = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        extra[k] = v
    res = run_trial(Path(args.bin_dir), args.port, args.ctx, args.ubatch, extra, args.prompt_chars, args.n_predict)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
