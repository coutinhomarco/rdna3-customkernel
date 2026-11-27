#!/usr/bin/env python3
"""Benchmark Wave 6 vs Wave 7 (v7=4 bit-exact & v7=1 full-speed, both with PREFILL_TAIL=1) at 64K and 128K."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3
import bench_128k

WAVE6_BASE = {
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


def build_window_prompts(target_chars: int, tail_chars: int):
    cuda_dir = Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda")
    files = sorted(list(cuda_dir.glob("*.cu")) + list(cuda_dir.glob("*.cuh")))
    buf = []
    total = 0
    for f in files:
        txt = f.read_text(errors="ignore")
        header = f"\n// === FILE: {f.name} ===\n"
        buf.append(header + txt)
        total += len(header) + len(txt)
        if total >= target_chars + 20000:
            break
    full = "".join(buf)
    corpus = full[:target_chars]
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
    # Tail snippet sized so follow-up prompt_n has a ~70-100 token partial tail (testing bulk_tile tail!)
    tail_snip = Path(cuda_dir / "mmvq.cu").read_text()[1000 : 1000 + tail_chars]
    tail_code = (
        prefix
        + f"Additional file:\n{fence}cpp\n{tail_snip}\n{fence}\n\n"
        + "Now write a clean, self-contained C++17 SPSC lock-free ring buffer with power-of-two capacity, "
        + "cache-line padding, batch push/pop, and unit tests. Clean code only.\n```cpp\n"
    )
    return cold_code, cached_copy, tail_code


def run_one(name: str, ctx: int, ubatch: int, extra_env: dict, prompts, n_predict: int = 384, port: int = 18086):
    cold_code, cached_copy, tail_code = prompts
    bdir = bench_rdna3.BUILD_BIN
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bdir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LD_PRELOAD"] = "/usr/lib/libjemalloc.so.2"
    env.update(WAVE6_BASE)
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
        "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0",
        "--no-spec-draft-backend-sampling",
        "--no-ui", "--host", "127.0.0.1", "--port", str(port), "-lv", "2",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        bench_128k.wait_health(port, proc)
        _ = bench_128k.query(port, "Hello", 16, cache_prompt=False, timeout=120.0)
        r_cold = bench_128k.query(port, cold_code, n_predict, cache_prompt=True)
        r_copy = bench_128k.query(port, cached_copy, n_predict, cache_prompt=True)
        r_tail = bench_128k.query(port, tail_code, n_predict, cache_prompt=True)
        vram = bench_128k.read_vram_gib()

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
            "vram_gib": vram,
            "cold_code": summ(r_cold),
            "cached_copy": summ(r_copy),
            "tail_code": summ(r_tail),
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
    # 64K (~58K tokens, tail ~590 tok = 512 + 78 partial tail!)
    p64 = build_window_prompts(185000, 1450)
    # 128K (~123K tokens, exact same 372187 chars as bench_128k.py, tail ~335 tok = 256 + 79 partial tail!)
    p128 = build_window_prompts(372187, 700)

    configs = [
        ("wave6",         {}),
        ("wave7_exact",   {"GGML_RDNA3_ATTN_V7": "4", "GGML_RDNA3_PREFILL_TAIL": "1"}),
        ("wave7_fast",    {"GGML_RDNA3_ATTN_V7": "1", "GGML_RDNA3_PREFILL_TAIL": "1"}),
    ]

    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave7_results.json")
    results = {"64k": {}, "128k": {}}

    for wname, ctx, ub, prompts in [("64k", 65536, 512, p64), ("128k", 131072, 256, p128)]:
        print(f"\n=== {wname.upper()} Context (-c {ctx} -ub {ub}, n_predict=384) ===", flush=True)
        for cname, env in configs:
            t0 = time.monotonic()
            d = run_one(cname, ctx, ub, env, prompts, 384)
            dt = time.monotonic() - t0
            results[wname][cname] = d
            out_path.write_text(json.dumps(results, indent=2))
            c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
            print(
                f"  {cname:14s} ({dt:5.1f}s) | VRAM={d['vram_gib']:5.2f} "
                f"| cold_pf={c['prompt_tps']:6.2f} (n={c['prompt_n']}) "
                f"| code1={c['pred_tps']:5.2f} ({c['draft_acc']}/{c['draft_n']}) [{c['sha256']}] "
                f"| copy={cp['pred_tps']:5.2f} ({cp['draft_acc']}/{cp['draft_n']}) [{cp['sha256']}] "
                f"| tail_pf={tl['prompt_tps']:6.2f} (n={tl['prompt_n']}, {tl['prompt_ms']:.0f}ms) "
                f"| code2={tl['pred_tps']:5.2f} ({tl['draft_acc']}/{tl['draft_n']}) [{tl['sha256']}]",
                flush=True,
            )

    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
