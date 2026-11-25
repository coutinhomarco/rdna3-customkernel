#!/usr/bin/env python3
"""Compare the same held-out targets and full next-token distributions with llama.cpp."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", required=True, type=Path)
parser.add_argument("--stock-bin", required=True, type=Path)
parser.add_argument("--candidate-lib", required=True, type=Path)
parser.add_argument("--model", required=True, type=Path)
parser.add_argument("--corpus", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--ubatch", type=int, choices=[256, 512], default=256)
a = parser.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
logits = a.out / "stock-wiki-logits.kld"
assert not logits.exists(), logits
results = {}
for name in ["stock", "candidate", "stock-replay"]:
    directory = (a.candidate_lib if name == "candidate" else a.stock_bin).resolve()
    args = [
        str(a.binary.resolve()),
        "-m",
        str(a.model.resolve()),
        "-f",
        str(a.corpus.resolve()),
        "-c",
        "4096",
        "--chunks",
        "4",
        "-b",
        "512",
        "-ub",
        str(a.ubatch if name == "candidate" else 256),
        "-fa",
        "on",
        "-ctk",
        "q5_0",
        "-ctv",
        "q4_0",
        "-ngl",
        "all",
        "--device",
        "Vulkan0",
        "-t",
        "8",
        "-tb",
        "8",
        "--kl-divergence-base",
        str(logits.resolve()),
    ]
    if name != "stock":
        args += ["--kl-divergence"]
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(directory) + ":" + str(a.stock_bin.resolve()),
        "LD_PRELOAD": str(directory / "libggml-vulkan.so.1"),
    }
    log = a.out / (name + "-wiki.log")
    with log.open("w") as f:
        proc = subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT)
        loaded = set()
        guard = None
        gpu = next(
            Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")
        ).parent
        while proc.poll() is None:
            try:
                for line in Path(f"/proc/{proc.pid}/maps").read_text().splitlines():
                    if "libggml-vulkan.so.1" in line:
                        loaded.add(line.split(maxsplit=5)[-1])
                available = (
                    int(
                        re.search(
                            r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()
                        )[1]
                    )
                    / 2**20
                )
                gtt = int((gpu / "mem_info_gtt_used").read_text()) / 2**30
                if available < 6 or gtt > 3:
                    guard = {"mem_available_gib": available, "gtt_gib": gtt}
                    proc.terminate()
                    break
            except FileNotFoundError:
                pass
            time.sleep(0.4)
        proc.wait(timeout=60)
        if guard or proc.returncode:
            raise RuntimeError((guard, proc.returncode, log))
    assert len(loaded) == 1 and Path(next(iter(loaded))).parent.resolve() == directory
    results[name] = {"backend": list(loaded)[0], "command": args}
    if name == "stock":
        assert logits.stat().st_size > 1_000_000_000


def metrics(file):
    result = file.read_text()
    fields = {}
    for label in [
        "Mean PPL(Q)",
        "Mean PPL(base)",
        "Mean PPL(Q)/PPL(base)",
        "Mean    KLD",
        "Same top p",
        "99.0%   KLD",
    ]:
        m = re.search(
            re.escape(label) + r"\s*:\s*([-+\d.eE]+)(?: ±\s*([-+\d.eE]+))?", result
        )
        if not m:
            raise RuntimeError(label)
        fields[label] = {
            "value": float(m[1]),
            "reported_uncertainty": float(m[2]) if m[2] else None,
        }
    return fields


fields = metrics(a.out / "candidate-wiki.log")
results["metrics"] = fields
results["stock_replay_metrics"] = metrics(a.out / "stock-replay-wiki.log")
results["scored_positions"] = 4 * (4096 - 1 - 4096 // 2)
results["corpus_sha256"] = hashlib.sha256(a.corpus.read_bytes()).hexdigest()
(a.out / "perplexity.json").write_text(json.dumps(results, indent=2) + "\n")
print(fields, flush=True)
# Remove just the intermediate produced by this invocation after both passes have succeeded.
logits.unlink()
