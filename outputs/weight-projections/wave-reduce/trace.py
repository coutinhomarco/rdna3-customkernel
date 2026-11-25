"""Compare matching cycles and attribute HIP event time to each changed kernel family."""
import argparse
import collections
import gzip
import json
from pathlib import Path
import re
import statistics

FAMILIES = {"act_panelL3dot": "IQ4_XS projection",
            "rowwaveL7project": "Multi-row projection",
            "fused_iq4_swiglu": "Split-wave SwiGLU"}

def family(symbol):
    return next((name for pattern, name in FAMILIES.items() if pattern in symbol), None)

def read(path, mode):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        events = [line.split() for line in source]
    assert len(events) == 16384
    starts = [i for i, fields in enumerate(events) if "top_k_radix_init" in fields[3]]
    samples = []
    pattern = re.compile(r"ELb([01])EEEv")
    reference = None
    for start, stop in zip(starts, starts[1:]):
        times = collections.Counter()
        counts = collections.Counter()
        dispatch = []
        for duration, grid, block, symbol in events[start:stop]:
            group = family(symbol)
            if group:
                flag = pattern.search(symbol)
                assert flag and int(flag[1]) == int(mode != 0), symbol
                symbol = pattern.sub("EEEv", symbol, count=1)
            name = group or "Other kernels"
            times[name] += float(duration)
            counts[name] += 1
            dispatch.append((symbol, grid, block))
        if reference is None:
            reference = dispatch
        assert dispatch == reference
        samples.append(dict(ms=dict(times), calls=dict(counts)))
    assert len(samples) == 5
    assert all(s["calls"] == samples[0]["calls"] for s in samples)
    assert set(samples[0]["calls"]) == {*FAMILIES.values(), "Other kernels"}
    return reference, samples

def compare(control, candidate):
    a, left = read(control, 0)
    b, right = read(candidate, 7)
    if a != b:
        raise ValueError("Non-matching kernel sequence or dispatch dimensions")
    result = {}
    for name, calls in left[0]["calls"].items():
        times = [statistics.mean(s["ms"][name] for s in samples) for samples in (left, right)]
        result[name] = dict(calls_per_cycle=calls, control_ms=times[0], candidate_ms=times[1],
                            delta_ms=times[1] - times[0])
    return dict(families=result, control_cycles=left, candidate_cycles=right)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(compare(args.control, args.candidate), indent=2) + "\n")
