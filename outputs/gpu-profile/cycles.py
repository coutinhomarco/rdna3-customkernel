"""Measure complete, repeating DFlash decode cycles in RX 7900 XT HIP event traces."""
import argparse
import collections
import gzip
import hashlib
import json
import statistics
from pathlib import Path

from summarize import category


def operations(cycle):
    """Give the original gate and normalization paths the same identity as their replacements."""
    i = 0
    while i < len(cycle):
        duration, grid, block, kernel = cycle[i]
        if "op_addff" in kernel and i + 2 < len(cycle):
            activation, product = cycle[i + 1:i + 3]
            if "op_softplus" in activation[3] and "op_mulff" in product[3] and (grid, block) == product[1:3]:
                width = int(block.split(",")[1])
                if width in (4, 5) and block == f"24,{width},1":
                    yield ("softplus gate", width), "State-space softplus gate", 3, duration + activation[0] + product[0]
                    i += 3
                    continue
        if "softplus_gateILb1" in kernel:
            yield ("softplus gate", int(grid.split(",")[0])), "State-space softplus gate", 1, duration
        elif "weighted_rmsILi1024ELi1" in kernel or "rms_norm_f32IfLi1024ELi4ELb1ELb1ELb0ELb0" in kernel:
            yield ("weighted RMSNorm", grid), "Specialized weighted RMSNorm", 1, duration
        else:
            yield (kernel, grid, block), category(kernel), 1, duration
        i += 1


def measure(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as trace:
        events = []
        for line in trace:
            duration, grid, block, kernel = line.split()
            events.append((float(duration), grid, block, kernel))
    starts = [i for i, row in enumerate(events) if "top_k_radix_init" in row[3]]
    if len(starts) < 3:
        raise ValueError(f"Need at least two complete draft selection cycles in {path}")
    samples = []
    reference = None
    for start, end in zip(starts, starts[1:]):
        cycle = events[start:end]
        sequence = [row[1:] for row in cycle]
        if reference is None:
            reference = sequence
        elif sequence != reference:
            raise ValueError(f"Kernel sequence or dispatch dimensions changed at event {start} in {path}")
        groups = collections.defaultdict(float)
        counts = collections.Counter()
        normalized = []
        for identity, family, calls, duration in operations(cycle):
            normalized.append(identity)
            groups[family] += duration
            counts[family] += calls
        samples.append({"start": start, "end_exclusive": end, "launches": len(cycle),
                        "total_ms": sum(groups.values()), "family_ms": dict(groups), "family_launches": dict(counts)})
    encoded = json.dumps(normalized, separators=(",", ":")).encode()
    return {"trace_events": len(events), "complete_cycles": len(samples), "cycles": samples,
            "normalized_sequence_sha256": hashlib.sha256(encoded).hexdigest(),
            "mean_total_ms": statistics.mean(s["total_ms"] for s in samples),
            "mean_family_ms": {name: statistics.mean(s["family_ms"][name] for s in samples) for name in groups}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.trace), indent=2) + "\n")
