from pathlib import Path
from statistics import mean, median
from collections import defaultdict
import argparse, gzip, json


def summarize(path, variant):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as src:
        e = [r.split() for r in src if r.strip()]
    times = defaultdict(list)
    for i, pack in enumerate(e):
        if "act_panelL4pack" not in pack[3]:
            continue
        c = pack[1].split(",")[1]
        if variant == "fused":
            if i + 1 >= len(e):
                continue
            f = e[i + 1]
            if "fused_iq4_swiglu" not in f[3] or f"Li{c}E" not in f[3]:
                continue
            group = e[i : i + 2]
        else:
            if i + 4 >= len(e):
                continue
            a, b, d, g = e[i + 1 : i + 5]
            if not (
                "act_panelL3dot" in a[3]
                and a[1] == "4352,1,1"
                and a[1:] == d[1:]
                and pack[1:] == b[1:]
                and "unary_gated_op_kernel" in g[3]
                and "op_silu" in g[3]
                and f"Li{c}E" in a[3]
            ):
                continue
            group = e[i : i + 5]
        times[c].append(sum(float(r[0]) for r in group))
    if set(times) != {"4", "5"}:
        raise ValueError("Missing a speculative width in the trace")
    return {
        c: {
            "groups": len(v),
            "total_ms": sum(v),
            "mean_us": 1000 * mean(v),
            "median_us": 1000 * median(v),
        }
        for c, v in times.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure complete gate/up/SwiGLU blocks in v3.1 and fused HIP event traces."
    )
    parser.add_argument("control", type=Path)
    parser.add_argument("fused", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                v: summarize(p, v)
                for v, p in [("v3.1", args.control), ("fused", args.fused)]
            },
            indent=2,
        )
    )
