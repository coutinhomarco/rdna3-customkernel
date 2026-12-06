#!/usr/bin/env python3
"""WS-19D Live Held-Out Coding-Agent Replay Benchmark:
Evaluates DFlash2-v2 vs DFlash2-v3 on strictly held-out multi-turn coding-agent prompts
(from heldout_agent_replay.jsonl), reporting per-prompt t/s, AL, step_ms, and SHA-256 parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request

MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
SERVER_BIN = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-server"

W18_ENV = {
    "GGML_RDNA3_DFLASH2_VOCAB_TRIM": "98304",
    "GGML_RDNA3_FAST_TOPK": "1",
    "GGML_RDNA3_FUSE_SWIGLU_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_Q8": "1",
    "GGML_RDNA3_FUSE_DRAFT_TAIL": "1",
    "GGML_RDNA3_GDN_MMQ_NORM": "1",
    "GGML_RDNA3_GDN_FUSE_CONV_PREP": "1",
    "GGML_RDNA3_MOE_FUSE_Q8": "1",
    "GGML_RDNA3_FUSE_SHARED_EXPERT": "1",
    "GGML_RDNA3_FUSE_HC_PRE_MLP": "1",
    "GGML_RDNA3_FUSE_SPARSE_ATTN_PREP": "1",
    "GGML_RDNA3_FUSE_INDEXER_TOPK": "1",
    "GGML_RDNA3_KV_PAD_STRIDE_FIX": "1",
    "GGML_RDNA3_DFLASH2_ATTN_MIX_TAP": "1",
    "GGML_RDNA3_BATCH_COPY": "1",
    "GGML_RDNA3_MAPPED_H2D": "0",
    "GGML_RDNA3_FUSE_DRAFT_CONV_NORM": "1",
    "GGML_RDNA3_FUSE_MOE_ROUTER_TOPK": "1",
    "GGML_RDNA3_FUSE_MOE_RED_SHGATE": "1",
    "GGML_RDNA3_QSA_FILL_TKM_DEFER": "1",
    "GGML_RDNA3_FUSE_K_ROPE_FWHT_SET_ROWS": "1",
    "GGML_RDNA3_FUSE_V_FWHT64_SET_ROWS": "1",
    "GGML_RDNA3_FUSE_QSA_INDEXER_Q5_0": "1",
    "GGML_RDNA3_PERSISTENT_KPOOL_META": "1",
    "GGML_RDNA3_SPARSE_TOPK_COMPACT": "1",
    "GGML_RDNA3_SPARSE_FA_GQA8": "1",
}


def wait_server(port: int, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("Server timeout")


def run_one(port: int, prompt: str, n_predict: int) -> dict:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompts", default="/home/marco/Projects/dflash2-train/data/heldout_agent_replay.jsonl")
    ap.add_argument("--spec-type", default="draft-dflash2")
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--port", type=int, default=8122)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    prompts = [json.loads(ln) for ln in open(args.prompts) if ln.strip()][:12]
    env = os.environ.copy()
    env.update(W18_ENV)
    cmd = [
        SERVER_BIN,
        "-m", MODEL_TGT,
        "-md", args.draft,
        "-ngl", "999",
        "-ngld", "999",
        "-c", "32768",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "-ctk", "q5_0",
        "-ctv", "q4_0",
        "--spec-type", args.spec_type,
        "--spec-draft-n-max", "3",
        "--port", str(args.port),
        "--host", "127.0.0.1",
        "-np", "1",
        "--no-webui",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(args.port)
        # Warmup
        run_one(args.port, prompts[0]["prompt"][:1000], 16)
        runs = []
        for i, p in enumerate(prompts):
            res = run_one(args.port, p["prompt"], args.n_predict)
            t = res.get("timings", {})
            content = res.get("content", "")
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
            pred_n = int(t.get("predicted_n", 0))
            draft_n = int(t.get("draft_n", 0))
            draft_acc = int(t.get("draft_n_accepted", 0))
            steps = max(1, pred_n - draft_acc)
            al = pred_n / float(steps)
            pred_ms = float(t.get("predicted_ms", 0.0))
            runs.append(
                {
                    "idx": i,
                    "source": p["source"],
                    "kind": p["kind"],
                    "prompt_n": int(t.get("prompt_n", 0)),
                    "pred_n": pred_n,
                    "pred_tps": round(float(t.get("predicted_per_second", 0.0)), 2),
                    "al": round(al, 3),
                    "ms_per_step": round(pred_ms / steps, 2),
                    "draft_n": draft_n,
                    "draft_acc": draft_acc,
                    "sha": sha,
                }
            )
        avg_tps = round(sum(r["pred_tps"] for r in runs) / len(runs), 2)
        avg_al = round(sum(r["al"] for r in runs) / len(runs), 3)
        avg_step = round(sum(r["ms_per_step"] for r in runs) / len(runs), 2)
        out = {
            "label": args.label,
            "draft": args.draft,
            "spec_type": args.spec_type,
            "avg_tps": avg_tps,
            "avg_al": avg_al,
            "avg_step_ms": avg_step,
            "runs": runs,
        }
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        json.dump(out, open(args.out_json, "w"), indent=2)
        print(f"[{args.label}] n={len(runs)} | avg_tps={avg_tps:.2f} | avg_AL={avg_al:.3f} | avg_step={avg_step:.2f}ms")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
