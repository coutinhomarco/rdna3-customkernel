import argparse, hashlib, json, os, re, statistics, subprocess
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(
    description="Benchmark the six IQ4_XS prompt projection shapes on gfx1100"
)
for flag in ("bench", "control", "candidate", "model", "out"):
    parser.add_argument("--" + flag, type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
names = [
    "blk.0.attn_gate.weight",
    "blk.0.attn_qkv.weight",
    "blk.1.ffn_down.weight",
    "blk.2.ffn_up.weight",
    "blk.7.attn_output.weight",
    "blk.11.attn_q.weight",
]
counts = {
    (5120, 17408): 76,
    (17408, 5120): 42,
    (6144, 5120): 37,
    (5120, 6144): 34,
    (5120, 10240): 34,
    (5120, 12288): 10,
}
data = []
for columns in (183, 256, 512):
    reference = None
    for tile in (0, 32, 48, 64, 96, 128, 0, 128, 96, 64, 48, 32, 0):
        library = args.candidate if tile else args.control
        env = {
            **os.environ,
            "LD_PRELOAD": "/usr/lib/libjemalloc.so.2",
            "LD_LIBRARY_PATH": str(library.resolve()),
            "GGML_RDNA3_PROMPT_TILE": str(tile),
        }
        output = args.out / "out.f32"
        proc = subprocess.run(
            [args.bench.resolve(), args.model, output, str(columns), *names],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        arr = np.memmap(output, "f4", "r")
        if reference is None:
            reference = arr.copy()
        tensors = {}
        pos = 0
        for line in proc.stdout.splitlines():
            name, type_name, k, rows, us = line.split()
            k, rows = int(k), int(rows)
            assert name in names and type_name.lower() == "iq4_xs"
            stop = pos + columns * rows
            v = arr[pos:stop]
            ref = reference[pos:stop]
            assert len(v) == columns * rows and np.isfinite(v).all()
            same = np.array_equal(v, ref)
            if same:
                nmse = maxabs = 0
            else:
                err = v.astype("f8") - ref
                nmse = float(np.sum(err * err) / np.sum(ref.astype("f8") ** 2))
                maxabs = float(np.abs(err).max())
                assert nmse < 1e-5, (columns, tile, name, nmse)
            tensors[name] = {
                "k": k,
                "rows": rows,
                "us": float(us),
                "model_count": counts[(k, rows)],
                "bit_identical": bool(np.array_equal(v.view("u4"), ref.view("u4"))),
                "nmse": nmse,
                "max_abs": maxabs,
            }
            pos = stop
        assert pos == len(arr) and len(tensors) == len(names)
        data.append(
            {
                "columns": columns,
                "tile": tile,
                "tensors": tensors,
                "sha256": hashlib.sha256(arr).hexdigest(),
            }
        )
        del arr
        (args.out / "runs.json").write_text(json.dumps(data, indent=2) + "\n")
        print(
            columns,
            tile,
            round(sum(t["us"] * t["model_count"] for t in tensors.values()) / 1000, 2),
            all(r["bit_identical"] for r in tensors.values()),
            flush=True,
        )
summary = []
for c in (183, 256, 512):
    measurements = {}
    for tile in (0, 32, 48, 64, 96, 128):
        rows = [r for r in data if r["columns"] == c and r["tile"] == tile]
        med = {n: statistics.median(r["tensors"][n]["us"] for r in rows) for n in names}
        measurements[tile] = {
            "us": med,
            "weighted_ms": sum(
                med[n] * rows[0]["tensors"][n]["model_count"] for n in names
            )
            / 1000,
            "identical": all(
                t["bit_identical"] for r in rows for t in r["tensors"].values()
            ),
        }
    summary.append({"columns": c, "tiles": measurements})
(args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
