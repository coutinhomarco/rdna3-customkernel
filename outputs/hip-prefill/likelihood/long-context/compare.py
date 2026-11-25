"""Compare full-vocabulary next-token predictions at two depths in a continuous text."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def captured(path):
    with path.open("rb") as f:
        vocab, count, end = map(int, np.fromfile(f, np.uint32, 3))
        if count != 511 or end != int(path.stem):
            raise ValueError(f"Unexpected checkpoint metadata in {path}")
        ids = np.fromfile(f, np.int32, count)
        offset = f.tell()
    if path.stat().st_size != offset + 4 * count * vocab:
        raise ValueError(f"Wrong capture length in {path}")
    return ids, np.memmap(path, np.float32, "r", offset=offset, shape=(count, vocab))


def stats(control, candidate):
    ids, reference = captured(control)
    actual, trial = captured(candidate)
    if not np.array_equal(ids, actual) or reference.shape != trial.shape:
        raise ValueError(
            "The two captures used different target tokens or vocabulary sizes"
        )
    log_base, log_trial, divergences, matches = [], [], [], []
    candidate_in_ref5, target_in_top5_ref, target_in_top5_trial = [], [], []
    for start in range(0, len(ids), 8):
        a = np.asarray(reference[start : start + 8], dtype=np.float64)
        b = np.asarray(trial[start : start + 8], dtype=np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite logits")
        a -= a.max(axis=1)[:, None]
        b -= b.max(axis=1)[:, None]
        a -= np.log(np.exp(a).sum(axis=1))[:, None]
        b -= np.log(np.exp(b).sum(axis=1))[:, None]
        targets = ids[start : start + len(a)]
        row = np.arange(len(a))
        log_base.extend(a[row, targets])
        log_trial.extend(b[row, targets])
        ref_top = a.argmax(axis=1)
        trial_top = b.argmax(axis=1)
        matches.extend(ref_top == trial_top)
        # Include ties with the fifth log probability in each distribution.
        ref_cutoff = np.partition(a, -5, axis=1)[:, -5]
        trial_cutoff = np.partition(b, -5, axis=1)[:, -5]
        candidate_in_ref5.extend(a[row, trial_top] >= ref_cutoff)
        target_in_top5_ref.extend(a[row, targets] >= ref_cutoff)
        target_in_top5_trial.extend(b[row, targets] >= trial_cutoff)
        divergences.extend((np.exp(a) * (a - b)).sum(axis=1))
    delta = np.asarray(log_base) - np.asarray(log_trial)
    return {
        "scored": len(ids),
        "vocabulary": int(reference.shape[1]),
        "candidate_top_in_control_top5": int(sum(candidate_in_ref5)),
        "target_in_control_top5": int(sum(target_in_top5_ref)),
        "target_in_candidate_top5": int(sum(target_in_top5_trial)),
        "nll_worse_by_over_half_nat": int(np.count_nonzero(delta > 0.5)),
        "nll_better_by_over_half_nat": int(np.count_nonzero(delta < -0.5)),
        "max_target_nll_increase": float(delta.max()),
        "max_target_nll_decrease": float(-delta.min()),
        "targets_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "control_ppl": math.exp(-np.mean(log_base)),
        "candidate_ppl": math.exp(-np.mean(log_trial)),
        "ppl_ratio": math.exp(np.mean(delta)),
        "paired_mean_delta_nll": float(np.mean(delta)),
        "paired_position_se": float(delta.std(ddof=1) / math.sqrt(len(ids))),
        "same_top": int(sum(matches)),
        "mean_kl": float(np.mean(divergences)),
        "p99_kl": float(np.quantile(divergences, 0.99)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    controls = sorted(args.control.glob("*.bin"), key=lambda path: int(path.stem))
    if len(controls) != 2:
        raise ValueError("Expected two checkpoints")
    results = {p.stem: stats(p, args.candidate / p.name) for p in controls}
    args.out.write_text(json.dumps(results, indent=2) + "\n")
