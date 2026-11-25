#!/usr/bin/env python3
"""Compare local fast-128 launchers on the same long prefix and answer tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from fixture import snapshot, tasks
from generation import measure
from score import grade

package = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="a new directory for logs, answers and a shared prefix checkpoint")
parser.add_argument("--window", choices=[64, 128], type=int, required=True)
parser.add_argument("--control", type=Path, default=package.parent / "rdna3-decode-v2/fast-128")
parser.add_argument("--candidate", type=Path, default=package / "fast-128")
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--reason", action="store_true", help="score the two thinking questions in place of copying and coding")
parser.add_argument("--expanded", action="store_true", help="also grade eight JSON tasks and the incident report; with --reason, grade all eight JSON tasks")
parser.add_argument("--own-prefix", action="store_true", help="score each engine from its own independently computed prefix")
parser.add_argument("--probabilities", action="store_true", help="capture 48 positions with five pre-sampling log probabilities on each coding task")
parser.add_argument("--port", type=int, default=18758)
args = parser.parse_args()
args.out = args.out.resolve()
args.out.mkdir(parents=True, exist_ok=False)
tokens, rows, pad = (63200, 658, 310) if args.window == 64 else (128000, 1324, 453)
text = snapshot(rows, pad)
history = [{"role": "user", "content": text}, {"role": "assistant", "content": "READY"}]
state = {"filename": "prefix.bin"}
result = {"window": args.window * 1024, "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(), "runs": {}}


def post(path, obj=None):
    data = None if obj is None else json.dumps(obj).encode()
    url = f"http://127.0.0.1:{args.port}/{path}"
    with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=1800) as response:
        return json.load(response)


def body(messages, limit):
    return dict(messages=messages, temperature=0, seed=42, max_tokens=limit, cache_prompt=True,
                chat_template_kwargs={"enable_thinking": args.reason})


def user(question):
    return {"role": "user", "content": question}


for name, launcher in [("control", args.control), ("candidate", args.candidate)]:
    run = {"tasks": []}
    if args.own_prefix:
        state = {"filename": f"prefix-{name}.bin"}
    with (args.out / f"{name}.log").open("w") as log:
        proc = subprocess.Popen([launcher.resolve(), "--ctx-size", str(args.window * 1024), "--port", str(args.port),
                                 "--slot-save-path", str(args.out), "--spec-draft-n-max", "4"],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} server exited during startup")
                try:
                    if post("health")["status"] == "ok":
                        break
                except (URLError, OSError):
                    pass
                time.sleep(0.3)
            else:
                raise TimeoutError("server startup")
            if post("props")["default_generation_settings"]["n_ctx"] != args.window * 1024:
                raise RuntimeError("unexpected context window")
            prefix = post("v1/chat/completions", {**body(history[:1], 8), "cache_prompt": False})
            run["prefix"] = prefix["timings"]
            run["fresh_answer"] = prefix["choices"][0]["message"]["content"]
            if run["prefix"]["cache_n"] or abs(run["prefix"]["prompt_n"] - tokens) > 64:
                raise RuntimeError("unexpected cached or processed token count")
            if name == "control" or args.own_prefix:
                post("slots/0?action=save", state)
            post("slots/0?action=erase", {})
            run["restored"] = post("slots/0?action=restore", state)
            if not args.reason:
                run["copy"] = measure(post, body, history, user, args.repeat, tokens)
            for task in sorted(tasks(), key=lambda t: t["kind"] != "code"):
                if args.reason:
                    keep = task["kind"] == "json" if args.expanded else task["name"] in ("midnight handoffs", "cross-file invoices")
                else:
                    keep = args.expanded or task["kind"] == "code"
                if keep:
                    reply = post("v1/chat/completions", body(history + [user(task["prompt"])], 2048 if args.reason else 1600))
                    choice = reply["choices"][0]
                    row = dict(kind=task["kind"], name=task["name"], answer=choice["message"]["content"] or "",
                               finish=choice["finish_reason"], timings=reply["timings"])
                    row["verdict"] = grade(row, task)
                    run["tasks"].append(row)
            if args.probabilities:
                probabilities = {}
                for task in [t for t in tasks() if t["kind"] == "code"]:
                    request = {**body(history + [user(task["prompt"])], 48), "logprobs": True,
                               "top_logprobs": 5, "post_sampling_probs": False}
                    reply = post("v1/chat/completions", request)
                    probabilities[task["name"]] = reply["choices"][0]["logprobs"]["content"]
                (args.out / f"{name}-probabilities.json").write_text(json.dumps(probabilities) + "\n")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=60)
    result["runs"][name] = run
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
