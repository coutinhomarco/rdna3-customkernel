"""Find complete IQ4_XS gate/up/SwiGLU groups in a HIP event sample."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    with gzip.open(path, "rt") as src:
        events = [line.split() for line in src if line.strip()]
    total = sum(float(r[0]) for r in events)
    sums = Counter()
    widths = Counter()
    for i in range(len(events) - 4):
        a, g, b, u, s = events[i : i + 5]
        if not (
            "act_panelL4pack" in a[3]
            and b[1:] == a[1:]
            and "act_panelL3dot" in g[3]
            and g[1] == "4352,1,1"
            and u[1:] == g[1:]
            and "unary_gated_op_kernel" in s[3]
            and "op_silu" in s[3]
        ):
            continue
        width = int(a[1].split(",")[1])
        if width not in (4, 5) or f"Li{width}E" not in g[3]:
            continue
        widths[width] += 1
        for label, event in zip(
            ("first_pack", "gate_dot", "second_pack", "up_dot", "swiglu"),
            (a, g, b, u, s),
        ):
            sums[label] += float(event[0])
    target = sum(sums.values())
    return {
        "events": len(events),
        "sample_ms": total,
        "groups_by_columns": widths,
        "groups_ms": target,
        "percent_of_sample": 100 * target / total,
        "stage_ms": sums,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({p.name: summarize(p) for p in args.trace}, indent=2))
