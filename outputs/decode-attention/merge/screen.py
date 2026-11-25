"""Compare five partition merges with the exact v3.1 attention kernel on gfx1100."""

from pathlib import Path
import argparse, hashlib, json, os, statistics, subprocess
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    small = [
        (65, 1, False),
        (99, 2, True),
        (317, 4, True),
        (507, 6, True),
        (811, 7, True),
        (513, 5, True),
        (1025, 8, True),
        (131003, 3, True),
    ]
    hot = [(n, q, True) for n in (65536, 131072) for q in (1, 4, 5)]
    hot.extend((n,q,True) for n in (63232,128032) for q in (4,5))
    rows = []
    for head_major in (True,) if a.merge_only else (True, False):
        for n, q, mask in hot if a.merge_only else small + hot:
            env = os.environ.copy()
            for flag, on in [("RDNA_HEAD_MAJOR", head_major), ("RDNA_TEST_MASK", mask)]:
                if on:
                    env[flag] = "1"
                else:
                    env.pop(flag, None)
            env.pop("RDNA_MERGE_ONLY", None)
            if a.merge_only:
                env["RDNA_MERGE_ONLY"] = "1"
            if mask and (n, q, mask) in small:
                env["RDNA_EMPTY_ROW"] = "1"
            else:
                env.pop("RDNA_EMPTY_ROW", None)
            path = a.out / "out.f32"
            r = subprocess.run(
                [
                    a.bench.resolve(),
                    str(n),
                    str(q),
                    str(41 if a.merge_only else 17 if (n, q, mask) in hot else 3),
                    path,
                    "0",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            if r.returncode:
                raise RuntimeError(r.stderr)
            record = dict(head_major=head_major, n=n, queries=q, mask=mask, rounds=[])
            ref = None
            for line in r.stdout.splitlines():
                seq, mode, dim, cols, gpu, wall = line.split()
                assert int(dim) == n and int(cols) == q
                data = Path(str(path) + "." + seq).read_bytes()
                assert (
                    len(data) == q * 24 * 256 * 4
                    and np.isfinite(np.frombuffer(data, "<f4")).all()
                )
                if "RDNA_EMPTY_ROW" in env:
                    assert (
                        np.frombuffer(data, "<f4").reshape(q, 24, 256)[-1] == 0
                    ).all()
                if ref is None:
                    ref = data
                record["rounds"].append(
                    dict(
                        mode=int(mode),
                        gpu_ms=float(gpu),
                        wall_ms=float(wall),
                        sha256=hashlib.sha256(data).hexdigest(),
                        exact=ref == data,
                    )
                )
            assert len(record["rounds"]) == 13
            rows.append(record)
            (a.out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
            assert all(v["exact"] for v in record["rounds"]), (n, q, head_major)
            print(n, q, head_major, flush=True)
    summary = []
    for row in rows:
        meds = [
            statistics.median(x["gpu_ms"] for x in row["rounds"] if x["mode"] == mode)
            for mode in range(6)
        ]
        summary.append(
            {k: v for k, v in row.items() if k != "rounds"} | {"median_gpu_ms": meds}
        )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
