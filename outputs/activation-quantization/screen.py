"""Time six wave quantizers using the shapes observed in the v3 decode trace."""

import argparse, hashlib, json, os, statistics, subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
for opt in ("out", "control", "candidate", "bench", "profile"):
    p.add_argument("--" + opt, type=Path, required=True)
args = p.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
import gzip

counts = {}
with gzip.open(args.profile, "rt") as f:
    for line in f:
        parts = line.split()
        if "quantize_q8_1" not in parts[3]:
            continue
        grid = tuple(map(int, parts[1].split(",")))
        if grid[1] not in (4, 5):
            continue
        # Quantize_q8_1 uses 256 input elements per x group on the traced GPU.
        key = f"{grid[0] * 256}/{grid[1]}"
        counts[key] = counts.get(key, 0) + 1
records = []
initial = {}
for seed, order in [
    (9241, (0, 1, 2, 3, 4, 5, 6, 0)),
    (40381, (0, 6, 5, 4, 3, 2, 1, 0)),
]:
    for mode in order:
        rt = args.candidate if mode else args.control
        env = {
            **os.environ,
            "GGML_RDNA3_Q8_VECTOR": str(mode),
            "LD_LIBRARY_PATH": str(rt.resolve()),
            "LD_PRELOAD": "/usr/lib/libjemalloc.so.2",
        }
        path = args.out / "buffer.raw"
        r = subprocess.run(
            [args.bench.resolve(), path, str(seed)],
            env=env,
            capture_output=True,
            text=True,
        )
        if r.returncode:
            raise RuntimeError(r.stderr)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        initial.setdefault(seed, digest)
        times = {}
        for line in r.stdout.splitlines():
            width, stride, padded, cols, us = line.split()
            key = (
                f"{width}/{cols}"
                if width == stride == padded
                else f"{width}/{cols}/stride{stride}/pad{padded}"
            )
            times[key] = float(us)
        assert len(times) == 14 and set(counts) <= times.keys()
        records.append(
            {
                "seed": seed,
                "mode": mode,
                "sha256": digest,
                "median_us": times,
                "identical": digest == initial[seed],
            }
        )
        (args.out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
        assert records[-1]["identical"], (mode, seed)
        print(
            mode,
            seed,
            sum(v * times[k] for k, v in counts.items()) / sum(counts.values()),
            flush=True,
        )
modes = {}
for m in range(7):
    sample = [r for r in records if r["mode"] == m]
    med = {
        k: statistics.median(r["median_us"][k] for r in sample)
        for k in sample[0]["median_us"]
    }
    modes[m] = {
        "median_us": med,
        "weighted_us": sum(v * med[k] for k, v in counts.items())
        / sum(counts.values()),
    }
selected = min(modes, key=lambda k: modes[k]["weighted_us"])
(args.out / "summary.json").write_text(
    json.dumps(dict(modes=modes, v3_launch_counts=counts, selected=selected), indent=2)
    + "\n"
)
