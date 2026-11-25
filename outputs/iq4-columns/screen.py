"""Compare IQ4_XS column schedules on six real projections at four and five columns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

names = ("blk.0.attn_gate.weight", "blk.0.attn_qkv.weight", "blk.1.ffn_down.weight",
         "blk.2.ffn_up.weight", "blk.7.attn_output.weight", "blk.11.attn_q.weight")
parser = argparse.ArgumentParser()
for name in ("bench", "model", "runtime", "out"):
    parser.add_argument("--" + name, required=True, type=Path)
parser.add_argument("--mode-env", default="GGML_RDNA3_IQ4_COLUMNS")
parser.add_argument("--modes", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1, 0])
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
records = []
reference = {}
env = {**os.environ, "LD_LIBRARY_PATH": str(args.runtime.resolve()),
       "LD_PRELOAD": "/usr/lib/libjemalloc.so.2", "GGML_RDNA3_IQ4_PANEL":"1"}
output = args.out / "projection.f32"
for mode in args.modes:
    for width in (4, 5):
        cmd = [args.bench.resolve(), args.model.resolve(), output.resolve(), str(width), *names]
        run = subprocess.run(cmd, env={**env, args.mode_env: str(mode)},
                             capture_output=True, text=True, check=True)
        samples = {}
        with output.open("rb") as src:
            for line in run.stdout.splitlines():
                name, kind, k, rows, us = line.split()
                assert kind.lower() == "iq4_xs" and float(us) > 0
                size = int(rows) * width * 4
                data = src.read(size)
                assert len(data) == size
                digest = hashlib.sha256(data).hexdigest()
                previous = reference.setdefault((width, name), digest)
                if previous != digest:
                    raise ValueError(f"Changed output for mode {mode}, {name}, width {width}")
                samples[name] = {"k": int(k), "rows": int(rows), "us": float(us), "sha256": digest}
            assert not src.read(1) and tuple(samples) == names
        records.append({"mode": mode, "width": width, "tensors": samples})
        temp = args.out / "runs.tmp"
        temp.write_text(json.dumps(records, indent=2) + "\n")
        temp.replace(args.out / "runs.json")
    print(mode, len(records), flush=True)
summary = {}
for width in (4, 5):
    summary[width] = {}
    for mode in sorted(set(args.modes)):
        group = [r["tensors"] for r in records if (r["width"],r["mode"]) == (width,mode)]
        medians = {name: statistics.median(r[name]["us"] for r in group) for name in names}
        summary[width][mode] = {"sum_us": sum(medians.values()), "median_us": medians}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
