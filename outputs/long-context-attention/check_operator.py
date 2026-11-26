"""Compare v2 and the built serving library on complete ggml graphs and FP64 rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference64", "bench", "control", "candidate", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, q in ((4099, 129), (32768, 256), (131072, 256), (65536, 512)):
        for mask in ("causal", "finite"):
            refpath = args.out / f"ref-{n}-{q}-{int(mask == 'finite')}.f64"
            if not refpath.exists():
                subprocess.run([args.reference64.resolve(), str(n), str(q), str(int(mask == "finite")), refpath], check=True)
            ref = np.fromfile(refpath, "<f8").reshape(6, 3, 256)
            rounds = []
            for name in ("control", "candidate", "candidate", "control"):
                runtime = getattr(args, name).resolve()
                data = args.out / "attention.f32"
                env = dict(os.environ, MASK_EMPTY="1", HEAD_MAJOR="1", GGML_RDNA3_DECODE="1",
                           GGML_RDNA3_PREFILL="12", GGML_RDNA3_TUNED_PREFILL=str(int(name == "candidate")),
                           LD_LIBRARY_PATH=str(runtime), LD_PRELOAD="/usr/lib/libjemalloc.so.2")
                cmd = [args.bench.resolve(), "hip", str(n), str(q), "13", data]
                if mask == "finite":
                    cmd.append("explicit-mask")
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
                assert "attention:" in proc.stderr
                buf = data.read_bytes()
                y = np.frombuffer(buf, "<f4").reshape(q, 24, 256)
                assert np.isfinite(y).all() and (y[-1] == 0).all()
                sample = y[[0, 1, q//3, q//2, q-2, q-1]][:, [0, 7, 23]]
                nmse = np.sum((sample-ref)**2) / np.sum(ref**2)
                digest = hashlib.sha256(buf).hexdigest()
                assert nmse < .001 and (not rounds or digest == rounds[0]["sha256"]), (n, q, mask, name)
                ms = float(re.search(r"median_ms=([\d.]+)", proc.stdout)[1])
                rounds.append(dict(build=name, ms=ms, sha256=digest, sampled_nmse=nmse))
            rows.append(dict(keys=n, queries=q, mask=mask, rounds=rounds))
            (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(n, q, mask, [r["ms"] for r in rounds], flush=True)


if __name__ == "__main__":
    main()
