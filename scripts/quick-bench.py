#!/usr/bin/env python3
"""Minimal, dependency-free decode benchmark for a running llama-server.

Sends greedy (temperature 0) requests and prints decode tok/s, draft acceptance and a SHA-256 of the
generated text so two builds/flag sets can be compared for identical output.

  python3 scripts/quick-bench.py                      # coding + copy tasks, 3 repeats each
  python3 scripts/quick-bench.py --task coding -n 384 --url http://127.0.0.1:8080
  python3 scripts/quick-bench.py --prompt-file my_prompt.txt

Note: for apples-to-apples numbers use the same context size, the same prompt and the same --n-predict
on both sides, and discard the first (warm-up) run. See docs/BENCHMARKING.md.
"""
import argparse
import hashlib
import json
import statistics
import sys
import urllib.request

CODING = (
    "Write a complete, well-commented Python module implementing an LRU cache with O(1) get/put, "
    "thread safety, a TTL option and unit tests using pytest. Output only code."
)
PASSAGE = (
    "The quick brown fox jumps over the lazy dog while the cat watches from the windowsill. "
    "Numbers: 3.14159, 2.71828, 1.41421, 1.61803. Identifiers: alpha_beta_gamma, delta-epsilon, zeta42.\n"
)
COPY = (
    "Repeat the following text exactly, three times, with no commentary:\n\n"
    + PASSAGE * 6
)


def post(url, payload):
    req = urllib.request.Request(
        url + "/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.load(resp)


def run(url, prompt, n_predict, cache_prompt):
    r = post(url, {
        "prompt": prompt, "n_predict": n_predict, "temperature": 0, "top_k": 1,
        "cache_prompt": cache_prompt, "stream": False,
    })
    t = r["timings"]
    return {
        "prompt_n": t.get("prompt_n", 0),
        "prompt_tps": t.get("prompt_per_second", 0.0),
        "pred_n": t["predicted_n"],
        "pred_tps": t["predicted_per_second"],
        "draft_n": t.get("draft_n", 0),
        "draft_acc": t.get("draft_n_accepted", 0),
        "sha": hashlib.sha256(r.get("content", "").encode()).hexdigest()[:16],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--task", choices=["coding", "copy", "both"], default="both")
    ap.add_argument("--prompt-file")
    ap.add_argument("-n", "--n-predict", type=int, default=384)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()

    tasks = []
    if a.prompt_file:
        tasks.append(("custom", open(a.prompt_file).read()))
    else:
        if a.task in ("coding", "both"):
            tasks.append(("coding", CODING))
        if a.task in ("copy", "both"):
            tasks.append(("copy", COPY))

    print("warm-up ...", flush=True)
    try:
        run(a.url, "Hello", 8, False)
    except OSError as e:
        sys.exit(f"cannot reach llama-server at {a.url} ({e}); start it with scripts/run-server.sh "
                 f"(PORT=... must match --url)")
    for name, prompt in tasks:
        rows = [run(a.url, prompt, a.n_predict, True) for _ in range(a.repeats)]
        tps = [r["pred_tps"] for r in rows]
        acc = rows[-1]
        shas = {r["sha"] for r in rows}
        print(f"[{name}] decode tok/s: median {statistics.median(tps):.2f}  "
              f"min {min(tps):.2f}  max {max(tps):.2f}  | draft accepted {acc['draft_acc']}/{acc['draft_n']} "
              f"| tokens {acc['pred_n']} | sha256[:16] {','.join(sorted(shas))}"
              f"{'' if len(shas) == 1 else '  (NON-DETERMINISTIC across repeats!)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
