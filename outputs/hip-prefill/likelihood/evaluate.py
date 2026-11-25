"""Measure the change in next-token distributions under identical input histories."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

METRICS = (
    "Mean PPL(Q)",
    "Mean PPL(base)",
    "Mean PPL(Q)/PPL(base)",
    "Mean    KLD",
    "Same top p",
    "99.0%   KLD",
)


def metrics(text):
    results = {}
    for name in METRICS:
        match = re.search(re.escape(name) + r"\s*:\s*([-+\d.eE]+)(?: ±\s*(\S+))?", text)
        if not match:
            raise ValueError(f"Missing metric {name}")
        uncertainty = float(match[2]) if match[2] is not None else math.nan
        results[name] = {
            "value": float(match[1]),
            "reported_uncertainty": uncertainty if math.isfinite(uncertainty) else None,
        }
    return results


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "binary",
        "control",
        "bulk",
        "tiled",
        "observer",
        "model",
        "corpus",
        "out",
    ):
        parser.add_argument("--" + argument, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    logits = (args.out / "baseline.kld").resolve()
    data = {
        "corpus_sha256": sha256(args.corpus),
        "ctx": 16384,
        "chunks": 1,
        "scored_positions": 8191,
        "runs": {},
    }
    for name, runtime, mode in (
        ("reference", args.control, 0),
        ("v3-replay", args.control, 0),
        ("bulk-3", args.bulk, 3),
        ("tiled", args.tiled, 12),
        ("tiled-residual", args.tiled, 17),
    ):
        command = [
            args.binary.resolve(),
            "-m",
            args.model.resolve(),
            "-f",
            args.corpus.resolve(),
            "-c",
            "16384",
            "--chunks",
            "1",
            "-b",
            "512",
            "-ub",
            "256",
            "--verbosity",
            "4",
            "-fa",
            "on",
            "-ctk",
            "q5_0",
            "-ctv",
            "q4_0",
            "-ngl",
            "all",
            "--device",
            "ROCm0",
            "-t",
            "8",
            "-tb",
            "8",
            "--kl-divergence-base",
            logits,
        ]
        if name != "reference":
            command.append("--kl-divergence")
        preload = "/usr/lib/libjemalloc.so.2"
        if mode:
            preload += ":" + str(args.observer.resolve())
        env = dict(
            os.environ,
            LD_LIBRARY_PATH=str(runtime.resolve())
            + ":"
            + str(args.binary.resolve().parent),
            LD_PRELOAD=preload,
            GGML_RDNA3_DECODE="1",
            GGML_RDNA3_PREFILL=str(mode),
        )
        log = args.out / (name + ".log")
        with log.open("w") as f:
            subprocess.run(
                command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True
            )
        text = log.read_text()
        result = {
            "mode": mode,
            "metrics": {},
            "runtime_hip_sha256": sha256(runtime / "libggml-hip.so.1"),
        }
        if mode:
            symbol = re.search(r"prompt kernel [^ ]*(?:prefill|bulk_tile)[^ ]*", text)
            if not symbol:
                raise RuntimeError(f"Missing GPU dispatch in {log}")
            result["dispatch"] = symbol[0]
        if name == "reference":
            if not logits.is_file() or logits.stat().st_size == 0:
                raise RuntimeError(f"Missing reference logits in {log}")
        else:
            result["metrics"] = metrics(text)
        data["runs"][name] = result
        (args.out / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    logits.unlink()


if __name__ == "__main__":
    main()
