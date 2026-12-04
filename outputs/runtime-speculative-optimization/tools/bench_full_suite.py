#!/usr/bin/env python3
import argparse
import glob
import hashlib
import json
import statistics
import time
import urllib.request

URL = "http://127.0.0.1:8080"

def read_gpu_stats():
    vram_gib = None
    power_w = None
    for p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"):
        try:
            v = int(open(p).read().strip())
            if v > 1_000_000_000:
                vram_gib = v / (1024 ** 3)
                break
        except Exception:
            pass
    for p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average"):
        try:
            power_w = int(open(p).read().strip()) / 1e6
            break
        except Exception:
            pass
    return vram_gib, power_w

def post(prompt, n_predict, cache_prompt=True):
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
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", choices=["64k", "128k"], required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    for _ in range(60):
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    else:
        raise SystemExit("server did not become healthy")

    block = (
        "def compute_checksum(items, seed=0x9e3779b9):\n"
        "    acc = seed\n"
        "    for idx, val in enumerate(items):\n"
        "        acc = ((acc << 5) ^ (acc >> 2) ^ (idx + val)) & 0xffffffff\n"
        "    return acc\n\n"
    )
    reps = 900 if args.ctx == "64k" else 1860
    base_prompt = block * reps

    # 1. Populate context
    r0 = post(base_prompt, 1, cache_prompt=True)
    t0 = r0["timings"]
    print(f"[{args.label}] base_prefill: prompt_n={t0['prompt_n']} tps={t0['prompt_per_second']:.2f}", flush=True)

    # 2. Measure ~1024-token incremental prefill at populated depth
    inc_chunk = block * 16
    r_inc = post(base_prompt + inc_chunk, 1, cache_prompt=True)
    ti = r_inc["timings"]
    print(f"[{args.label}] inc_prefill: cache_n={ti.get('cache_n')} prompt_n={ti['prompt_n']} inc_tps={ti['prompt_per_second']:.2f}", flush=True)

    full_prefix = base_prompt + inc_chunk
    workloads = [
        ("coding", full_prefix + "# Task: Write a complete, well-commented Python module implementing an LRU cache with O(1) get/put, thread safety, a TTL option and unit tests using pytest. Output only code.\n", 256),
        ("reasoning", full_prefix + "# Task: A server has 3 retry policies: A=2 retries, B=4 retries, C=1 retry. Override order is env > cli > config. Given config=A, cli=B, env=unset, how many retries are used? Think step by step and end with 'FINAL: <number>'.\n", 256),
        ("prose", full_prefix + "# Task: Summarize the key architectural tradeoffs between recurrent linear-attention layers and full softmax attention in long-context language models in two clear paragraphs.\n", 256),
    ]

    summary = {"label": args.label, "ctx": args.ctx, "cache_n": ti.get("cache_n"), "inc_prefill_tps": ti["prompt_per_second"], "workloads": {}}
    peak_vram = 0.0
    powers = []

    for wname, wprompt, npred in workloads:
        rows = []
        for rep in range(4):
            r = post(wprompt, npred, cache_prompt=True)
            t = r["timings"]
            vram, pwr = read_gpu_stats()
            if vram and vram > peak_vram:
                peak_vram = vram
            if pwr:
                powers.append(pwr)
            sha = hashlib.sha256(r.get("content", "").encode()).hexdigest()[:16]
            if rep > 0:
                rows.append((t["predicted_per_second"], t.get("draft_n_accepted", 0), t.get("draft_n", 0), t["predicted_n"], sha))
        tps = [x[0] for x in rows]
        last = rows[-1]
        shas = sorted({x[4] for x in rows})
        acc_rate = (last[1] / last[2]) if last[2] > 0 else 0.0
        print(
            f"[{args.label}][{wname}] med={statistics.median(tps):.2f} min={min(tps):.2f} max={max(tps):.2f} tok/s "
            f"| acc={last[1]}/{last[2]} ({100*acc_rate:.1f}%) | n={last[3]} | sha={','.join(shas)}",
            flush=True,
        )
        summary["workloads"][wname] = {
            "median_tps": statistics.median(tps),
            "min_tps": min(tps),
            "max_tps": max(tps),
            "draft_accepted": last[1],
            "draft_n": last[2],
            "tokens": last[3],
            "shas": shas,
        }

    summary["peak_vram_gib"] = peak_vram
    summary["avg_power_w"] = statistics.mean(powers) if powers else None
    print(f"[{args.label}] peak_vram={peak_vram:.2f} GiB | avg_power={summary['avg_power_w']:.1f} W" if summary["avg_power_w"] else f"[{args.label}] peak_vram={peak_vram:.2f} GiB", flush=True)
    print("JSON_SUMMARY:" + json.dumps(summary))

if __name__ == "__main__":
    main()
