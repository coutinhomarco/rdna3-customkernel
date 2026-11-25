#!/usr/bin/env python3
"""Compare the two 128K reasoning answers from a common target and draft checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "vulkan-fast-128/bench"))
from fixture import snapshot, tasks
from score import grade

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
parser.add_argument("--port", type=int, default=18749)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def post(endpoint, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(f"http://127.0.0.1:{args.port}/{endpoint}", data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=1200) as response:
        return json.load(response)


def completion(messages, limit, cache=True):
    return post("v1/chat/completions", dict(
        messages=messages, temperature=0, seed=42, max_tokens=limit, cache_prompt=cache,
        chat_template_kwargs={"enable_thinking": True},
    ))


def message(role, content):
    return {"role": role, "content": content}


text = snapshot(1324, 453)
digest = hashlib.sha256(text.encode()).hexdigest()
assert digest == "05d5425aab0f70d82384f84db796d87023f2c66a23601d0fecc20c615df565f9"
base = [message("user", text)]
history = base + [message("assistant", "READY")]
questions = [t for t in tasks() if t["name"] in ("cross-file invoices", "midnight handoffs")]
state_file = {"filename": "reasoning.bin"}
output = {"snapshot_sha256": digest, "runs": {}}
with tempfile.TemporaryDirectory(dir=args.out, prefix="state-") as state:
    for engine, switch in [("hip128", "0"), ("native128", "1")]:
        run = {"answers": []}
        output["runs"][engine] = run
        with (args.out / f"{engine}-reasoning.log").open("w") as log:
            proc = subprocess.Popen(
                [root / "fast-128", "--ctx-size", "131072", "--port", str(args.port), "--slot-save-path", state],
                env={**os.environ, "GGML_RDNA3_DECODE": switch}, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(400):
                    if proc.poll() is not None:
                        raise RuntimeError(f"{engine} server exited")
                    try:
                        if post("health")["status"] == "ok":
                            break
                    except (URLError, OSError):
                        pass
                    time.sleep(0.3)
                else:
                    raise TimeoutError("startup timed out")
                assert post("props")["default_generation_settings"]["n_ctx"] == 131072
                if switch == "0":
                    prefix = completion(base, 8, cache=False)
                    output["cold_prefix"] = prefix["timings"]
                    assert prefix["timings"]["cache_n"] == 0 and 127900 <= prefix["timings"]["prompt_n"] <= 128100
                    output["saved"] = post("slots/0?action=save", state_file)
                    post("slots/0?action=erase", {})
                run["restored"] = post("slots/0?action=restore", state_file)
                for question in questions:
                    msgs = history + [message("user", question["prompt"])]
                    r = completion(msgs, 2048)
                    c = r["choices"][0]
                    row = dict(name=question["name"], answer=c["message"]["content"], finish=c["finish_reason"],
                               timings=r["timings"], usage=r["usage"],
                               prompt_sha256=hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest())
                    row["verdict"] = grade(row, question)
                    run["answers"].append(row)
                    print(engine, row["name"], row["verdict"]["passed"], row["usage"]["completion_tokens"],
                          row["timings"]["cache_n"], flush=True)
                    (args.out / "reasoning.json").write_text(json.dumps(output, indent=2) + "\n")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=60)
