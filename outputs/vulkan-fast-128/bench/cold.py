#!/usr/bin/env python3
"""Time one uncached fast-128 request in a fresh process, using only the Python standard library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("name")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--backend-dir", type=Path)
parser.add_argument(
    "--ubatch",
    type=int,
    choices=[128, 256, 512],
    help="Optional physical microbatch size",
)
parser.add_argument(
    "--launcher", type=Path, help="Use the standalone fast-128 prototype launcher"
)
parser.add_argument(
    "--ctx-size", type=int,
    help="Override the launcher context window. The prompt leaves 32 tokens for the answer.",
)
parser.add_argument("--port", type=int, default=18732)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
url = f"http://127.0.0.1:{args.port}"
target = (args.ctx_size or 131072) - 32
expected = ["NYX-4137", "AVO-6284", "KED-0753"]


def request(endpoint, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urlopen(
        Request(url + "/" + endpoint, data, {"Content-Type": "application/json"}),
        timeout=900,
    )


def api(endpoint, body=None):
    with request(endpoint, body) as res:
        return json.load(res)


def payload(text, stream=False):
    return dict(
        messages=[dict(role="user", content=text)],
        max_tokens=32,
        temperature=0,
        seed=42,
        cache_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
        stream=stream,
    )


def local_count(text):
    template = api("apply-template", payload(text))["prompt"]
    return len(
        api("tokenize", dict(content=template, parse_special=True, add_special=True))[
            "tokens"
        ]
    )


def project(n, padding):
    parts = [
        "Read this project snapshot. Three files contain a registry marker.\n# Padding:"
        + " x" * padding
        + "\n"
    ]
    for i in range(n):
        if i in (0, n // 2, n - 1):
            parts.append(
                "# registry marker = "
                + {0: expected[0], n // 2: expected[1], n - 1: expected[2]}[i]
                + "\n"
            )
        parts.append(
            f'\n# file: billing/rule_{i:04d}.py\nDEFAULT_{i} = {(i * 797) % 13217}\ndef compute_{i}(units: int, retries: int) -> int:\n    """Return the adjusted quota for billing route {i}."""\n    if retries > {i % 9 + 2}:\n        return 0\n    return max(0, units * {i % 43 + 2} - DEFAULT_{i})\n'
        )
    parts.append(
        "\nEnd of project. Return the three registry marker values in file order, separated by spaces. Reply with the values only."
    )
    return "".join(parts)


def prepare(offset):
    n = round(
        (target - 220)
        * 100
        / (local_count(project(103, 0)) - local_count(project(3, 0)))
    )
    for _ in range(5):
        tokens = local_count(project(n, 0)) + offset
        if 0 <= target - tokens <= 512:
            break
        n = max(3, round(n * (target - 220) / tokens))
    pad = 0
    for _ in range(5):
        text = project(n, pad)
        diff = target - (local_count(text) + offset)
        if not diff:
            return text
        pad += diff
        if pad < 0:
            raise RuntimeError("invalid negative padding")
    raise RuntimeError("prompt sizing failed")


launcher = Path.home() / ".local/bin/llm-server"
env = {**os.environ, "LLM_SERVER_SYNC_HERMES": "0"}
if args.backend_dir:
    env["LD_LIBRARY_PATH"] = str(args.backend_dir.resolve()) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
result = {
    "name": args.name,
    "target": target,
    "port": args.port,
    "power_profile": subprocess.check_output(
        ["powerprofilesctl", "get"], text=True
    ).strip(),
}
result["recipe_environment"] = {
    k: v for k, v in env.items() if k.startswith(("FA_", "GGML_VK_"))
}
command = (
    [str(args.launcher.resolve())] if args.launcher else [str(launcher), "fast-128"]
) + ["--port", str(args.port)]
if args.ctx_size:
    command += ["--ctx-size", str(args.ctx_size)]
if args.ubatch:
    command += ["--ubatch-size", str(args.ubatch)]
result["command"] = command
outfile = args.out / (args.name + ".json")
if outfile.exists():
    raise SystemExit(f"Run already exists: {outfile}")
gpu = next(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")).parent
stop = threading.Event()


def monitor():
    vmax = gmax = 0.0
    amin = 100.0
    while not stop.is_set():
        vr, gt = (
            int((gpu / f"mem_info_{k}_used").read_text()) / 2**30
            for k in ("vram", "gtt")
        )
        avail = (
            int(
                re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[
                    1
                ]
            )
            / 2**20
        )
        vmax = max(vmax, vr)
        gmax = max(gmax, gt)
        amin = min(amin, avail)
        if gt > 3 or avail < 6:
            result["memory_guard"] = {"gtt_gib": gt, "mem_available_gib": avail}
            proc.terminate()
            break
        stop.wait(0.25)
    result.update(
        peak_total_vram_gib=vmax, peak_gtt_gib=gmax, min_host_available_gib=amin
    )


with (args.out / (args.name + ".log")).open("w") as log:
    start = time.monotonic()
    proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    watch = threading.Thread(target=monitor)
    watch.start()
    try:
        for _ in range(400):
            if proc.poll() is not None:
                raise RuntimeError(f"server exit {proc.returncode}")
            try:
                if api("health")["status"] == "ok":
                    break
            except (URLError, OSError):
                pass
            time.sleep(0.3)
        else:
            raise RuntimeError("server did not become ready")
        result["startup_s"] = time.monotonic() - start
        result["server_ctx_size"] = api("props")["default_generation_settings"]["n_ctx"]
        assert result["server_ctx_size"] == target + 32
        libs = {
            line.split(maxsplit=5)[-1].strip()
            for line in Path(f"/proc/{proc.pid}/maps").read_text().splitlines()
            if "libggml-vulkan.so" in line
        }
        assert len(libs) == 1, libs
        lib = Path(libs.pop())
        if args.backend_dir:
            assert lib.parent == args.backend_dir.resolve(), lib
        result.update(
            loaded_backend=str(lib),
            backend_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        )
        warm = "Reply with the word ready."
        warm_resp = api("v1/chat/completions", payload(warm))
        text = prepare(warm_resp["usage"]["prompt_tokens"] - local_count(warm))
        result["prompt_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        body = payload(text, True)
        body["stream_options"] = {"include_usage": True}
        first = None
        answer = ""
        finish = None
        start = time.monotonic()
        with request("v1/chat/completions", body) as res:
            for line in res:
                if not line.startswith(b"data:"):
                    continue
                event = line.partition(b":")[2].strip()
                if event == b"[DONE]":
                    break
                obj = json.loads(event)
                if obj.get("error"):
                    raise RuntimeError(obj["error"])
                for choice in obj.get("choices", []):
                    token = choice["delta"].get("content") or ""
                    if token and first is None:
                        first = time.monotonic() - start
                    answer += token
                    finish = choice.get("finish_reason") or finish
                if obj.get("usage"):
                    result["usage"] = obj["usage"]
                if obj.get("timings"):
                    result["timings"] = obj["timings"]
        result.update(
            wall_s=time.monotonic() - start, ttft_s=first, answer=answer, finish=finish
        )
        result["exact_retrieval"] = answer.strip() == " ".join(expected)
        assert (
            result["usage"]["prompt_tokens"] == result["timings"]["prompt_n"] == target
        ), result
        assert result["timings"]["cache_n"] == 0 and first is not None, result
        print(
            args.name,
            result["timings"]["prompt_per_second"],
            result["ttft_s"],
            result["answer"],
            flush=True,
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=70)
        stop.set()
        watch.join()
        outfile.write_text(json.dumps(result, indent=2) + "\n")
