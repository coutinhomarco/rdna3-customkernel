"""Compare three gfx1100 staging layouts against the same HIP MMQ library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

p = argparse.ArgumentParser(description=__doc__)
for key in ("bench", "model", "control", "wave1", "wave2", "wave4", "out"):
    p.add_argument("--" + key, type=Path, required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
counts = {
    "blk.0.attn_gate.weight": 34,
    "blk.0.attn_qkv.weight": 34,
    "blk.1.ffn_down.weight": 42,
    "blk.2.ffn_up.weight": 76,
    "blk.7.attn_output.weight": 37,
    "blk.11.attn_q.weight": 10,
}
records = []
expected = {}
for width in (256, 512, 183):
    for seed, modes in [(9241, (0, 1, 2, 4, 0)), (40381, (0, 4, 2, 1, 0))]:
        for mode in modes:
            runtime = (getattr(args, f"wave{mode}") if mode else args.control).resolve()
            buf = args.out / "output.f32"
            env = dict(
                os.environ,
                LD_LIBRARY_PATH=str(runtime),
                LD_PRELOAD="/usr/lib/libjemalloc.so.2",
                GGML_BENCH_SEED=str(seed),
                GGML_RDNA3_PROMPT_TILE="0",
            )
            proc = subprocess.run(
                [args.bench.resolve(), args.model.resolve(), buf, str(width), *counts],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            with buf.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            key = (seed, width)
            expected.setdefault(key, digest)
            tensors = {}
            for row in proc.stdout.splitlines():
                name, kind, k, rows, micros = row.split()
                assert kind.lower() == "iq4_xs" and name in counts
                tensors[name] = {"k": int(k), "rows": int(rows), "us": float(micros)}
            assert set(tensors) == set(counts)
            assert (
                sum(width * v["rows"] * 4 for v in tensors.values())
                == buf.stat().st_size
            )
            rec = dict(
                seed=seed,
                width=width,
                mode=mode,
                tensors=tensors,
                sha256=digest,
                equal=digest == expected[key],
            )
            records.append(rec)
            (args.out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
            assert rec["equal"], (mode, seed, width)
            print(
                seed,
                width,
                mode,
                round(sum(tensors[k]["us"] * n for k, n in counts.items()) / 1000, 3),
                flush=True,
            )
buf.unlink()
summary = []
for width in (183, 256, 512):
    modes = {}
    for mode in (0, 1, 2, 4):
        rs = [r for r in records if r["width"] == width and r["mode"] == mode]
        us = {n: statistics.median(r["tensors"][n]["us"] for r in rs) for n in counts}
        modes[mode] = {
            "median_us": us,
            "weighted_ms": sum(us[n] * counts[n] for n in counts) / 1000,
        }
    summary.append({"width": width, "modes": modes})
(args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
