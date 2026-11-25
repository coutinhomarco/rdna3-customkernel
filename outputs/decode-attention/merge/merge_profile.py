"""Aggregate both HIP merge launches for compiled v3.1 and the cooperative variant."""

from pathlib import Path
from collections import defaultdict
import gzip, json, statistics, sys


def parse(path, cooperative):
    op = "cooperative_mergeILb" if cooperative else "5mergeILb"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        events = [l.split() for l in f if l.strip()]
    groups = defaultdict(list)
    for a, b in zip(events, events[1:]):
        if op + "0" not in a[3] or op + "1" not in b[3]:
            continue
        dims = [t[1].split(",") for t in (a, b)]
        if dims[0][1] != dims[1][1] or dims[1][0] != "1":
            continue
        heads = int(dims[0][1])
        if heads % 24:
            raise ValueError("Inconsistent grouped attention head count")
        groups[heads // 24].append((float(a[0]), float(b[0])))

    def summarize(v):
        times = [1000 * (a + b) for a, b in v]
        return dict(
            complete_pairs=len(v),
            first_gpu_ms=sum(x for x, _ in v),
            final_gpu_ms=sum(y for _, y in v),
            mean_pair_us=statistics.mean(times),
            median_pair_us=statistics.median(times),
        )

    return {
        "events": len(events),
        "total_gpu_ms": sum(float(r[0]) for r in events),
        "by_query_columns": {k: summarize(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cand = Path(sys.argv[2])
    out = Path(sys.argv[3])
    out.write_text(
        json.dumps(
            {"control": parse(root, False), "candidate": parse(cand, True)}, indent=2
        )
        + "\n"
    )
