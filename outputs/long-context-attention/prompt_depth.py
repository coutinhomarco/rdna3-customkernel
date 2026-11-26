"""Recover 16,384-token wall-time intervals from fresh direct benchmark logs."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def read(directory, window):
    run = json.loads((directory / f"{window}-direct.json").read_text())
    timing = run["prefix"]
    assert timing["cache_n"] == 0
    total = timing["prompt_n"]
    bounds = [0, *range(16384, total, 16384), total]
    log = (directory / f"{window}-direct.log").read_bytes()
    pattern = rb"task 0 \| prompt processing, n_tokens =\s*(\d+), progress = [\d.]+, t =\s*([\d.]+) s"
    times = {0: 0., total: timing["prompt_ms"]/1000}
    for count, elapsed in re.findall(pattern, log):
        count = int(count)
        if count in bounds[1:-1]:
            if count in times:
                raise ValueError(f"Duplicate prompt boundary {count}")
            times[count] = float(elapsed)
    assert set(times) == set(bounds)
    return {"prompt_sha256": run["prompt_sha256"], "log_sha256": hashlib.sha256(log).hexdigest(),
            "bounds": bounds, "cumulative_seconds": [times[x] for x in bounds],
            "interval_tok_s": [(b-a)/(times[b]-times[a]) for a,b in zip(bounds, bounds[1:])]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("control", "candidate", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    result = {}
    for w in (64,128):
        ctrl, tuned = read(a.control, w), read(a.candidate, w)
        assert ctrl["prompt_sha256"] == tuned["prompt_sha256"] and ctrl["bounds"] == tuned["bounds"]
        result[w] = {"v2": ctrl, "tuned": tuned}
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
