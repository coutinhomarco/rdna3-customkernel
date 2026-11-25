import hashlib, json, os, statistics, subprocess, sys
from pathlib import Path
import argparse

p = argparse.ArgumentParser(
    description="Compare actual shared and distinct activations under four dispatch modes"
)
for opt in ("bench", "model", "out", "control", "candidate", "observer"):
    p.add_argument("--" + opt, type=Path, required=True)
args = p.parse_args()
rt = args.candidate
m = args.model
out = args.out
out.mkdir(parents=True, exist_ok=True)
records = []
for cols in (4, 5):
    for seed, order in ((9241, (0, 1, 2, 3, 0)), (40381, (0, 3, 2, 1, 0))):
        digest = None
        for mode in order:
            lib = rt if mode else args.control
            env = dict(
                os.environ,
                LD_PRELOAD="/usr/lib/libjemalloc.so.2",
                LD_LIBRARY_PATH=str(lib.resolve()),
                GGML_RDNA3_REUSE=str(mode),
            )
            file = out / "result.f32"
            cmd = [args.bench.resolve(), m, file, str(cols), str(seed)]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(p.stderr)
            h = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest is None:
                digest = h
            rows = {}
            for line in p.stdout.splitlines():
                name, kinds, a, b, us = line.split()
                rows[name] = dict(types=kinds, rows=(int(a), int(b)), us=float(us))
            assert len(rows) == 9
            assert (
                sum(cols * sum(v["rows"]) * 4 for v in rows.values())
                == file.stat().st_size
            )
            records.append(
                dict(
                    columns=cols,
                    seed=seed,
                    mode=mode,
                    sha256=h,
                    identical=h == digest,
                    shapes=rows,
                )
            )
            (out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
            assert h == digest, (mode, cols)
            print(mode, cols, seed, flush=True)
    env.update(
        GGML_RDNA3_REUSE="3",
        LD_LIBRARY_PATH=str(rt.resolve()),
        LD_PRELOAD="/usr/lib/libjemalloc.so.2:" + str(args.observer.resolve()),
    )
    p = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    launched = [r for r in p.stderr.splitlines() if r.startswith("shared quantization")]
    assert launched, p.stderr
    (out / f"dispatch-{cols}.txt").write_text("\n".join(launched) + "\n")
summary = {}
for cols in (4, 5):
    summary[cols] = {}
    for mode in range(4):
        a = [r for r in records if r["columns"] == cols and r["mode"] == mode]
        summary[cols][mode] = {
            n: statistics.median(r["shapes"][n]["us"] for r in a)
            for n in a[0]["shapes"]
        }
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
