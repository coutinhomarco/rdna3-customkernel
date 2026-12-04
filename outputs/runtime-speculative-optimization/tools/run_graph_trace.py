#!/usr/bin/env python3
import argparse
from collections import defaultdict
import json
import os
import time
import urllib.request

URL = "http://127.0.0.1:8080"
GATE = "/tmp/gtrace_gate"

CODING = (
    "Write a complete, well-commented Python module implementing an LRU cache with O(1) get/put, "
    "thread safety, a TTL option and unit tests using pytest. Output only code."
)
PASSAGE = (
    "The quick brown fox jumps over the lazy dog while the cat watches from the windowsill. "
    "Numbers: 3.14159, 2.71828, 1.41421, 1.61803. Identifiers: alpha_beta_gamma, delta-epsilon, zeta42.\n"
)
COPY = "Repeat the following text exactly, three times, with no commentary:\n\n" + PASSAGE * 6

def post(prompt, n_predict, cache_prompt=False):
    req = urllib.request.Request(
        URL + "/completion",
        data=json.dumps({
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0,
            "top_k": 1,
            "cache_prompt": cache_prompt,
            "stream": False,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["coding", "copy"], required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("-n", "--n-predict", type=int, default=384)
    args = ap.parse_args()

    if os.path.exists(GATE):
        os.remove(GATE)
    if os.path.exists(args.trace):
        os.remove(args.trace)

    for _ in range(60):
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    else:
        raise SystemExit("server did not become healthy")

    prompt = CODING if args.task == "coding" else COPY
    # Warm up both graph shapes (prefill + decode) with gate OFF
    post("Hello", 8, cache_prompt=False)
    post(prompt, 32, cache_prompt=False)

    open(GATE, "w").close()
    try:
        r = post(prompt, args.n_predict, cache_prompt=False)
    finally:
        if os.path.exists(GATE):
            os.remove(GATE)

    t = r["timings"]
    print(f"=== {args.task} timings ===")
    print(json.dumps(t))

    counts = defaultdict(int)
    wall_us = defaultdict(float)
    gpu_us = defaultdict(float)
    extra_sum = defaultdict(int)
    with open(args.trace) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue
            k, w, g, ex = parts[0], float(parts[1]), float(parts[2]), int(parts[3])
            counts[k] += 1
            wall_us[k] += w
            gpu_us[k] += g
            extra_sum[k] += ex

    total_wall = t["prompt_ms"] + t["predicted_ms"]
    print(f"Total server wall (prompt+pred): {total_wall:.2f} ms (pred={t['predicted_ms']:.2f} ms, {t['predicted_per_second']:.2f} tok/s)")
    for k in sorted(counts):
        mb = f" ({extra_sum[k]/1e6:.2f} MB)" if "2" in k else (f" (extra_sum={extra_sum[k]})" if extra_sum[k] else "")
        print(f"  {k:18s}: {counts[k]:5d}x | host_wall={wall_us[k]/1000:8.3f} ms | gpu_active={gpu_us[k]/1000:8.3f} ms{mb}")

if __name__ == "__main__":
    main()
