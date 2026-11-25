#!/usr/bin/env python3
"""Evaluate identical long prompts in one fresh server process per backend."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import URLError
from fixture import snapshot, tasks
from generation import measure as measure_transcription

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("name")
parser.add_argument("--out", required=True, type=Path)
parser.add_argument(
    "--launcher",
    type=Path,
    help="Packaged fast-128 launcher. Default uses installed fast-128.",
)
parser.add_argument("--ubatch", type=int, choices=[256, 512], default=256)
parser.add_argument(
    "--code-only", action="store_true", help="Run only the four code-generation tasks"
)
parser.add_argument(
    "--reasoning-checks",
    action="store_true",
    help="In the code-only follow-up, also retry two long-context questions with thinking enabled",
)
parser.add_argument(
    "--code-tokens", type=int, default=600, help="Maximum output tokens per code task"
)
parser.add_argument("--ctx-size", type=int, help="Override the launcher context window")
parser.add_argument("--prefix-tokens", type=int, default=128000, help="Exact fresh project length")
parser.add_argument(
    "--transcription-repeats", type=int, default=0,
    help="Repeat a matched 512-token generation probe before the quality questions",
)
parser.add_argument("--backend", choices=["vulkan", "hip"], default="vulkan",
                    help="Backend library to verify in the live server process")
parser.add_argument("--port", type=int, default=18733)
args = parser.parse_args()
if args.ctx_size and args.prefix_tokens >= args.ctx_size:
    parser.error("Choose a prefix shorter than the context window to leave room for answers.")
dest = args.out.resolve()
dest.mkdir(parents=True, exist_ok=True)
outfile = dest / (args.name + ".json")
if outfile.exists():
    raise SystemExit("Result already exists")
url = f"http://127.0.0.1:{args.port}/"


def api(endpoint, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(
        Request(url + endpoint, data, {"Content-Type": "application/json"}),
        timeout=1200,
    ) as response:
        return json.load(response)


def canonical_hash(data):
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def user(msg):
    return {"role": "user", "content": msg}


def body(messages, n=512):
    return dict(
        messages=messages,
        temperature=0,
        seed=42,
        max_tokens=n,
        cache_prompt=True,
        chat_template_kwargs={"enable_thinking": False},
    )


def count(text):
    prompt = api("apply-template", body([user(text)]))["prompt"]
    return len(
        api("tokenize", dict(content=prompt, add_special=True, parse_special=True))[
            "tokens"
        ]
    )


def prepare(offset):
    target = args.prefix_tokens
    n = round((target - 300) * 100 / (count(snapshot(114)) - count(snapshot(14))))
    for _ in range(6):
        size = count(snapshot(n)) + offset
        if 0 <= target - size <= 700:
            break
        n = max(6, round(n * (target - 300) / size))
    pad = 0
    for _ in range(5):
        text = snapshot(n, pad)
        diff = target - (count(text) + offset)
        if diff == 0:
            return text
        pad += diff
        if pad < 0:
            raise ValueError("negative padding")
    raise ValueError("error sizing context")


results = dict(
    name=args.name,
    ubatch=args.ubatch,
    code_only=args.code_only,
    code_tokens=args.code_tokens,
    reasoning_checks=args.reasoning_checks,
    tasks=[],
)
command = (
    [str(args.launcher.resolve())]
    if args.launcher
    else [str(Path.home() / ".local/bin/llm-server"), "fast-128"]
)
command += ["--port", str(args.port), "--ubatch-size", str(args.ubatch)]
if args.ctx_size:
    command += ["--ctx-size", str(args.ctx_size)]
env = {**os.environ, "LLM_SERVER_SYNC_HERMES": "0"}
stop = threading.Event()


def monitor():
    gpu = next(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")).parent
    while not stop.wait(0.5):
        gtt = int((gpu / "mem_info_gtt_used").read_text()) / 2**30
        avail = (
            int(
                re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[
                    1
                ]
            )
            / 2**20
        )
        if gtt > 3 or avail < 6:
            results["memory_guard"] = [gtt, avail]
            proc.terminate()
            return


with (dest / (args.name + ".log")).open("w") as log:
    proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    watch = threading.Thread(target=monitor, daemon=True)
    watch.start()
    try:
        for _ in range(400):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                if api("health")["status"] == "ok":
                    break
            except (OSError, URLError):
                pass
            time.sleep(0.3)
        else:
            raise RuntimeError("server unavailable")
        results["server_ctx_size"] = api("props")["default_generation_settings"]["n_ctx"]
        if args.ctx_size:
            assert results["server_ctx_size"] == args.ctx_size
        maps = Path(f"/proc/{proc.pid}/maps").read_text()
        libs = {
            x.split(maxsplit=5)[-1]
            for x in maps.splitlines()
            if f"libggml-{args.backend}.so" in x
        }
        assert len(libs) == 1
        lib = Path(libs.pop())
        results["loaded_backend"] = str(lib)
        results["backend_sha256"] = hashlib.sha256(lib.read_bytes()).hexdigest()
        warm = "Tell me the word ready."
        offset = api("v1/chat/completions", body([user(warm)], 12))["usage"][
            "prompt_tokens"
        ] - count(warm)
        text = prepare(offset)
        base = [user(text)]
        results["snapshot_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        initial = body(base, 12)
        initial["cache_prompt"] = False
        cold = api("v1/chat/completions", initial)
        results["prefix"] = {
            "answer": cold["choices"][0]["message"]["content"],
            "timings": cold["timings"],
            "usage": cold["usage"],
        }
        assert cold["timings"]["prompt_n"] == args.prefix_tokens and cold["timings"]["cache_n"] == 0
        # Feed the same assistant turn into both engines, including if their initial responses differ.
        history = base + [{"role": "assistant", "content": "READY"}]
        if args.transcription_repeats:
            results["transcription"] = measure_transcription(
                api, body, history, user, args.transcription_repeats, args.prefix_tokens
            )
            outfile.write_text(json.dumps(results, indent=2) + "\n")
        selected = [t for t in tasks() if not args.code_only or t["kind"] == "code"]
        if args.reasoning_checks:
            assert args.code_only
            selected += [
                t
                for t in tasks()
                if t["name"] in ("cross-file invoices", "midnight handoffs")
            ]
        for task in selected:
            msgs = history + [user(task["prompt"])]
            post = body(msgs, args.code_tokens if task["kind"] == "code" else 256)
            thinking = args.reasoning_checks and task["kind"] == "json"
            if thinking:
                post["chat_template_kwargs"]["enable_thinking"] = True
                post["max_tokens"] = 2048
            resp = api("v1/chat/completions", post)
            choice = resp["choices"][0]
            row = dict(
                name=task["name"],
                kind=task["kind"],
                thinking=thinking,
                prompt_sha256=canonical_hash(msgs),
                answer=choice["message"]["content"],
                finish=choice["finish_reason"],
                usage=resp["usage"],
                timings=resp["timings"],
            )
            results["tasks"].append(row)
            print(
                args.name,
                row["name"],
                row["finish"],
                row["usage"]["completion_tokens"],
                flush=True,
            )
            outfile.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        stop.set()
        watch.join()
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=60)
        outfile.write_text(json.dumps(results, indent=2) + "\n")
