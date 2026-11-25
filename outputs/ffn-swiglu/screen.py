"""Compare the fused FFN with v3.1 and the intermediate pack-sharing prototype."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "model",
        "bench",
        "observer",
        "control",
        "sharing",
        "candidate",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for cols in (4, 5):
        for seed, order in (
            (9241, (0, -1, 1, 2, 3, 4, 0)),
            (40381, (0, 4, 3, 2, 1, -1, 0)),
        ):
            reference = None
            for mode in order:
                rt = (
                    args.control
                    if mode == 0
                    else args.sharing
                    if mode == -1
                    else args.candidate
                )
                env = {
                    **os.environ,
                    "LD_LIBRARY_PATH": str(rt.resolve()),
                    "GGML_RDNA3_REUSE": str(3 if mode == -1 else 0),
                    "GGML_RDNA3_SWIGLU": str(max(0, mode)),
                }
                cmd = [
                    args.bench.resolve(),
                    args.model,
                    out / "result.f32",
                    str(cols),
                    str(seed),
                ]

                def run(env):
                    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    if p.returncode:
                        raise RuntimeError(
                            f"bench returned {p.returncode}, mode {mode}, columns {cols}\n{p.stderr}"
                        )
                    return p

                p = run(env)
                data = (out / "result.f32").read_bytes()
                if reference is None:
                    reference = data
                rows = {}
                offset = 0
                for line in p.stdout.splitlines():
                    name, kinds, a, b, us = line.split()
                    size = cols * (int(a) + int(b)) * 4
                    fragment = data[offset : offset + size]
                    rows[name] = dict(
                        types=kinds,
                        rows=[int(a), int(b)],
                        us=float(us),
                        sha256=hashlib.sha256(fragment).hexdigest(),
                        identical=fragment == reference[offset : offset + size],
                    )
                    offset += size
                assert len(rows) == 8 and offset == len(data)
                records.append(
                    dict(
                        columns=cols,
                        seed=seed,
                        mode=mode,
                        sha256=hashlib.sha256(data).hexdigest(),
                        shapes=rows,
                    )
                )
                (out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
                if data != reference:
                    (out / "expected.f32").write_bytes(reference)
                    raise RuntimeError(
                        f"{cols=} {mode=} differs in {[name for name, v in rows.items() if not v['identical']]}"
                    )
                print(cols, seed, mode, flush=True)
                if seed == 9241 and mode > 0:
                    observed = run(
                        {
                            **env,
                            "LD_PRELOAD": ":".join(
                                filter(
                                    None,
                                    (
                                        env.get("LD_PRELOAD"),
                                        str(args.observer.resolve()),
                                    ),
                                )
                            ),
                        }
                    )
                    launches = [
                        s
                        for s in observed.stderr.splitlines()
                        if s.startswith("SwiGLU dispatch")
                    ]
                    if not launches:
                        raise RuntimeError(f"missing native dispatch {cols=} {mode=}")
                    (out / f"dispatch-{cols}-{mode}.txt").write_text(
                        "\n".join(launches) + "\n"
                    )
    summary = {}
    for cols in (4, 5):
        summary[cols] = {}
        for mode in (0, -1, 1, 2, 3, 4):
            runs = [r for r in records if r["columns"] == cols and r["mode"] == mode]
            summary[cols][mode] = {
                n: statistics.median(r["shapes"][n]["us"] for r in runs)
                for n in runs[0]["shapes"]
            }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
