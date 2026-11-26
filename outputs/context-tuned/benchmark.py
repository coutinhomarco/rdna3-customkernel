"""Check the context-tuned server against the original long-prompt quality fixtures."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "vulkan-fast-128/bench"))
from fixture import snapshot, tasks
from generation import measure
from score import grade

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--launcher", type=Path, required=True)
parser.add_argument("--window", type=int, choices=(64, 128), required=True)
parser.add_argument("--phase", choices=("direct", "thinking", "holdout", "paired", "profile"), required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--state", type=Path, help="Existing direct-run slot state to restore for a paired or held-out run")
parser.add_argument("--replay-state", type=Path, help="Replay direct or thinking answers on an existing prompt state")
parser.add_argument("--profile-library", type=Path, help="Compiled HIP event collector for the profile phase")
parser.add_argument("--port", type=int, default=18758)
parser.add_argument("--request-trace", type=Path, help="Write monotonic request intervals for external power sampling")
args = parser.parse_args()
if args.request_trace is not None and args.request_trace.exists():
    parser.error("--request-trace must refer to a new file")
if args.phase == "holdout":
    sys.path.insert(0, str(here.parent / "draft-width"))
    from holdout import tasks

out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
stem = f"{args.window}-{args.phase}"
result_path = out / (stem + ".json")
if result_path.exists():
    raise SystemExit(f"Result already exists at {result_path}")
state = out / (f"{args.window}-" + ("thinking" if args.phase == "thinking" else "direct") + ".bin")
restore_only = args.phase in ("holdout", "paired", "profile")
if args.replay_state is not None:
    if args.phase not in ("direct", "thinking") or args.state is not None:
        parser.error("--replay-state applies only to direct or thinking phases and takes one checkpoint")
    restore_only = True
    state = args.replay_state.resolve()
if args.state is not None:
    if not restore_only:
        parser.error("--state applies only to runs that restore a direct prompt")
    state = args.state.resolve()
if restore_only and not state.is_file():
    raise SystemExit(f"Missing direct-run state at {state}")
if not restore_only and state.exists():
    raise SystemExit(f"Saved prompt already exists at {state}")
env = os.environ.copy()
gate = out / (stem + ".gate")
trace = out / (stem + "-events.txt")
if args.phase == "profile":
    if args.profile_library is None or not args.profile_library.is_file():
        parser.error("the profile phase requires --profile-library")
    if gate.exists() or trace.exists():
        raise SystemExit(f"Existing trace or gate for {stem} in {out}")
    preload = [str(args.profile_library.resolve()), env.get("LD_PRELOAD", "")]
    env.update(LD_PRELOAD=":".join(p for p in preload if p), PROFILE_GATE=str(gate),
               PROFILE_FILE=str(trace), GGML_CUDA_DISABLE_GRAPHS="1")
elif args.profile_library is not None:
    parser.error("--profile-library applies only to the profile phase")
target, rows, pad, digest = {
    64: (63200, 658, 310, "9e714bffb647970d8d7869365a216eb35cb1f8949e54ad0fb4552d4e9cc840ba"),
    128: (128000, 1324, 453, "05d5425aab0f70d82384f84db796d87023f2c66a23601d0fecc20c615df565f9"),
}[args.window]


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(f"http://127.0.0.1:{args.port}/{path}", data, {"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(req, timeout=1800) as response:
        result = json.load(response)
    if args.request_trace is not None and path == "v1/chat/completions":
        sample = {"start": start, "end": time.monotonic(), "output_limit": payload["max_tokens"],
                  "timings": result["timings"]}
        with args.request_trace.open("a") as trace_file:
            trace_file.write(json.dumps(sample) + "\n")
    return result


def user(text):
    return {"role": "user", "content": text}


def body(messages, limit):
    return {"messages": messages, "temperature": 0, "seed": 42, "max_tokens": limit, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": args.phase == "thinking"}}


def run():
    text = snapshot(rows, pad)
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError("The generated benchmark prompt changed")
    prefix = [user(text)]
    result = {"window": args.window * 1024, "phase": args.phase, "prompt_sha256": digest, "tasks": []}
    if args.replay_state is not None:
        result["replayed_prefix"] = True
    if not restore_only:
        first = api("v1/chat/completions", {**body(prefix, 8), "cache_prompt": False})
        timing = first["timings"]
        if timing["cache_n"] != 0 or (args.phase == "direct" and timing["prompt_n"] != target):
            raise ValueError(f"Unexpected fresh prompt timing: {timing}")
        result["prefix"] = timing
        result["fresh_answer"] = first["choices"][0]["message"]["content"]
        result["saved"] = api("slots/0?action=save", {"filename": state.name})
        api("slots/0?action=erase", {})
    result["restored"] = api("slots/0?action=restore", {"filename": state.name})
    history = prefix + [{"role": "assistant", "content": "READY"}]
    if args.phase == "profile":
        result["warmup"] = measure(api, body, history, user, 1, target)
        gate.touch()
        try:
            result["copy"] = measure(api, body, history, user, 1, target)
        finally:
            gate.unlink(missing_ok=True)
        result["events"] = len(trace.read_text().splitlines())
        if result["events"] != 16384:
            raise RuntimeError(f"Expected 16,384 launches, observed {result['events']}")
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        return
    if args.phase in ("direct", "paired"):
        result["copy"] = measure(api, body, history, user, 3, target)
    for task in sorted(tasks(), key=lambda q: q["kind"] != "code"):
        if args.phase == "paired" and task["kind"] != "code":
            continue
        if args.phase == "thinking" and task["kind"] != "json":
            continue
        response = api("v1/chat/completions", body(history + [user(task["prompt"])],
                                                  2048 if args.phase == "thinking" else 1600))
        choice = response["choices"][0]
        row = {"kind": task["kind"], "name": task["name"], "answer": choice["message"]["content"] or "",
               "timings": response["timings"], "finish": choice["finish_reason"]}
        row["verdict"] = grade(row, task)
        result["tasks"].append(row)
    if args.phase == "paired":
        result["probs"] = {}
        for task in tasks():
            if task["kind"] != "code":
                continue
            request = body(history + [user(task["prompt"])], 48)
            request.update(logprobs=True, top_logprobs=5, post_sampling_probs=False)
            choice = api("v1/chat/completions", request)["choices"][0]
            content = choice["logprobs"]["content"]
            result["probs"][task["name"]] = [
                {"id": pos["id"], "top": [[v["id"], v["logprob"]] for v in pos["top_logprobs"]]}
                for pos in content
            ]
    result_path.write_text(json.dumps(result, indent=2) + "\n")


command = [str(args.launcher.resolve()), "--ctx-size", str(args.window * 1024), "--host", "127.0.0.1",
           "--port", str(args.port), "--slot-save-path", str(state.parent), "--spec-draft-n-max", "4"]
with (out / (stem + ".log")).open("w") as log:
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(300):
            if server.poll() is not None:
                raise RuntimeError(f"Server exited. See {log.name}")
            try:
                if api("health")["status"] == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.3)
        else:
            raise TimeoutError("Server startup timed out")
        run()
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=60)
