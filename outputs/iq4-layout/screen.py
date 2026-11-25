"""Bracket each sweep of IQ4_XS layouts with the existing llama.cpp kernel."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bench", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
runs = []
expected = None
for order in ([0, 1, 2, 3, 4, 5, 6, 7, 8, 0], [0, 8, 7, 6, 5, 4, 3, 2, 1, 0], [0, 3, 6, 1, 8, 5, 2, 7, 4, 0]):
    for mode in order:
        output = args.out / "projection.f32"
        result = subprocess.run([args.bench.resolve(), args.model, str(mode), output], capture_output=True, text=True, check=True)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        if expected is None:
            expected = digest
        shapes = {}
        for line in result.stdout.splitlines():
            name, k, rows, us = line.split()
            shapes[name] = dict(k=int(k), rows=int(rows), median_us=float(us))
        if len(shapes) != 6 or digest != expected:
            raise ValueError(f"mode {mode} failed six-shape reference comparison")
        runs.append(dict(mode=mode, tensors=shapes, output_sha256=digest))
        print(mode, round(sum(s["median_us"] for s in shapes.values()), 2), flush=True)
    (args.out / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
summary = {}
for mode in range(9):
    subset = [row["tensors"] for row in runs if row["mode"] == mode]
    shape_times = {name: statistics.median(row[name]["median_us"] for row in subset) for name in subset[0]}
    summary[mode] = dict(tensor_us=shape_times, sum_us=sum(shape_times.values()))
(args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
