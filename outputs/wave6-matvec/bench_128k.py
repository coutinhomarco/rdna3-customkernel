#!/usr/bin/env python3
"""Benchmark 128K context (-c 131072 -ub 256) across Stock Vulkan, Stock HIP, Prior Repo Best (shared-slots), and Wave 6."""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL = Path.home() / "llama-benchmarks/models/Qwen3.8-27B-UD-IQ4_XS.gguf"
DRAFT = Path.home() / "llama-benchmarks/models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"

STOCK_VULKAN_BIN = Path("/home/marco/Projects/llama.cpp/build-vulkan-current/bin")
REPO_BASE_BIN    = Path("/home/marco/.local/share/rdna3-customkernel/shared-slots/runtime")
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

REPO_BASE_128K_ENV = {
    "GGML_RDNA3_DECODE": "1",
    "GGML_RDNA3_REUSE": "3",
    "GGML_RDNA3_SWIGLU": "4",
    "GGML_RDNA3_MERGE": "1",
    "GGML_RDNA3_PREFILL": "12",
    "GGML_RDNA3_TUNED_PREFILL": "1",
    "GGML_RDNA3_CONV_CONCAT": "3",
    "GGML_RDNA3_SCORE": "5",
    "GGML_RDNA3_RMS_WAVE": "1",
    "GGML_RDNA3_SOFTPLUS_GATE": "2",
    "LLAMA_SHARE_RS_SLOTS": "1",
}

WAVE6_128K_ENV = {
    **REPO_BASE_128K_ENV,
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


def read_vram_gib() -> float:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        try:
            v = int(Path(p).read_text().strip())
            if v > 100_000_000:
                return round(v / (1024 ** 3), 3)
        except Exception:
            pass
    return 0.0


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 180.0):
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{out[-1500:]}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server failed to become healthy")


def query(port: int, prompt: str, n_predict: int, cache_prompt: bool = True, timeout: float = 1200.0):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {e.code} from /completion: {body[:500]}") from e


def count_tokens(port: int, text: str) -> int:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60.0) as r:
        return len(json.loads(r.read().decode())["tokens"])


def build_120k_prompts(target_chars: int = 355000):
    cuda_dir = Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda")
    files = sorted(list(cuda_dir.glob("*.cu")) + list(cuda_dir.glob("*.cuh")))
    buf = []
    total = 0
    for f in files:
        txt = f.read_text(errors="ignore")
        header = f"\n// === FILE: {f.name} ===\n"
        buf.append(header + txt)
        total += len(header) + len(txt)
        if total >= target_chars + 10000:
            break
    corpus = "".join(buf)[:target_chars]
    target_block = Path(cuda_dir / "mmq.cuh").read_text()[2000:4600]
    first_line = target_block.splitlines()[0] + "\n" + target_block.splitlines()[1]
    fence = "`" * 3

    prefix = (
        f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{corpus}\n{fence}\n\n"
        f"BEGIN_TARGET_BLOCK\n{fence}cpp\n{target_block}\n{fence}\nEND_TARGET_BLOCK\n\n"
    )

    cold_code = (
        prefix
        + "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder "
        + "with unit tests and numerical accuracy checks. Output clean code only.\n```python\n"
    )
    cached_copy = (
        prefix
        + "Repeat the exact code inside BEGIN_TARGET_BLOCK verbatim without any commentary:\n"
        + f"{fence}cpp\n{first_line}\n"
    )
    # ~200-token follow-up prompt at ~122K depth to measure late-context follow-up prefill + 2nd coding decode
    followup_spec = (
        "Now design a complete, self-contained C++17 single-header ring buffer and thread-safe "
        "work-stealing task queue for GPU command submission. Requirements:\n"
        "1. Lock-free single-producer single-consumer (SPSC) fast path using std::atomic acquire/release.\n"
        "2. Cache-line padding (alignas(64)) to prevent false sharing between head and tail indices.\n"
        "3. Fixed power-of-two capacity template parameter with bitmask wrap-around.\n"
        "4. Batch push and batch pop APIs returning the number of items transferred.\n"
        "5. Work-stealing deque supporting push_bottom, pop_bottom, and steal_top.\n"
        "6. Comprehensive unit tests verifying FIFO order, wrap-around, full/empty edge cases, "
        "and multi-threaded producer-consumer stress tests with checksum verification.\n"
        "7. Zero external dependencies beyond the C++17 standard library.\n"
        "Output clean, compilable C++17 code only.\n```cpp\n"
    )
    cached_code2 = prefix + followup_spec
    return cold_code, cached_copy, cached_code2


def calibrate_prompts(port: int, target_tokens: int = 123000):
    lo, hi = 250000, 420000
    best_chars = 355000
    for _ in range(7):
        mid = (lo + hi) // 2
        cold_code, _, _ = build_120k_prompts(mid)
        nt = count_tokens(port, cold_code)
        best_chars = mid
        if abs(nt - target_tokens) < 400:
            break
        if nt < target_tokens:
            lo = mid
        else:
            hi = mid
    prompts = build_120k_prompts(best_chars)
    nt = count_tokens(port, prompts[0])
    print(f"Calibrated prompt: {best_chars} chars -> {nt} tokens (target ~{target_tokens})", flush=True)
    return prompts


def run_config(name: str, bin_dir: Path, device: str, env_override: dict, prompts_box: list, n_predict: int = 384, port: int = 18080):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if device == "ROCm0":
        env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2" + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    env.update(env_override)

    cmd = [
        str(bin_dir / "llama-server"),
        "-m", str(MODEL),
        "--device", device, "-ngl", "all", "--fit", "off",
        "-c", "131072", "-np", "1", "-b", "512", "-ub", "256",
        "-t", "8", "-tb", "8", "-fa", "on", "-ctk", "q5_0", "-ctv", "q4_0",
        "--load-mode", "none", "--cache-ram", "0", "--cache-prompt", "--ctx-checkpoints", "8",
        "-md", str(DRAFT), "--spec-type", "draft-dflash",
        "--spec-draft-type-k", "q5_0", "--spec-draft-type-v", "q4_0",
        "--spec-draft-device", device, "--spec-draft-ngl", "all",
        "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0",
        "--no-spec-draft-backend-sampling",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_health(port, proc)
        if not prompts_box:
            prompts_box.append(calibrate_prompts(port, target_tokens=123000))
        cold_code, cached_copy, cached_code2 = prompts_box[0]
        vram_idle = read_vram_gib()
        _ = query(port, "Hello", 16, cache_prompt=False, timeout=120.0)
        r_cold = query(port, cold_code, n_predict, cache_prompt=True)
        vram_after_cold = read_vram_gib()
        r_copy = query(port, cached_copy, n_predict, cache_prompt=True)
        r_code2 = query(port, cached_code2, n_predict, cache_prompt=True)
        vram_peak = max(vram_idle, vram_after_cold, read_vram_gib())

        def summ(res):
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
                "draft_acc": t.get("draft_n_accepted", 0),
                "draft_n": t.get("draft_n", 0),
                "sha256": hashlib.sha256(txt.encode()).hexdigest()[:16],
            }

        return {
            "vram_idle_gib": vram_idle,
            "vram_peak_gib": vram_peak,
            "cold_code": summ(r_cold),
            "cached_copy": summ(r_copy),
            "cached_code2": summ(r_code2),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        time.sleep(2.0)


def main():
    prompts_box = []
    configs = [
        ("wave6_hip",    WAVE6_BIN,        "ROCm0",   WAVE6_128K_ENV),
        ("repo_base",    REPO_BASE_BIN,    "ROCm0",   REPO_BASE_128K_ENV),
        ("stock_hip",    WAVE6_BIN,        "ROCm0",   STOCK_HIP_ENV),
        ("stock_vulkan", STOCK_VULKAN_BIN, "Vulkan0", {}),
    ]

    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/bench_128k_results.json")
    results = {}
    print("=== 128K Context (-c 131072 -ub 256, n_predict=384) ===", flush=True)
    for name, bdir, dev, env in configs:
        t0 = time.monotonic()
        d = run_config(name, bdir, dev, env, prompts_box, n_predict=384)
        dt = time.monotonic() - t0
        results[name] = d
        out_path.write_text(json.dumps(results, indent=2))
        c = d["cold_code"]
        cp = d["cached_copy"]
        c2 = d["cached_code2"]
        print(
            f"  {name:14s} ({dt:5.1f}s) | VRAM={d['vram_peak_gib']:5.2f} GiB "
            f"| cold_pf={c['prompt_tps']:6.2f} (n={c['prompt_n']}) "
            f"| code1={c['pred_tps']:5.2f} (n={c['pred_n']}) [{c['sha256']}] "
            f"| copy={cp['pred_tps']:5.2f} (n={cp['pred_n']}) [{cp['sha256']}] "
            f"| pf2={c2['prompt_tps']:6.2f} (n={c2['prompt_n']}) "
            f"| code2={c2['pred_tps']:5.2f} (n={c2['pred_n']}) [{c2['sha256']}]",
            flush=True,
        )

    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
