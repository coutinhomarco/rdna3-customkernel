#!/usr/bin/env python3
"""Time synchronized ggml and native attention calls and compare their outputs."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np


CASES = [
    (65, 1, False), (99, 2, True), (317, 4, True), (507, 6, True), (811, 7, True), (513, 5, True), (1025, 8, True), (2048, 1, True),
    (2048, 5, True), (16384, 1, True), (16384, 5, True), (65536, 1, True),
    (65536, 5, True), (131072, 1, True), (131072, 5, True), (131003, 3, True),
]


def measure(build, destination, backend, positions, queries, explicit_mask):
    path = destination / (backend + ".f32")
    environment = os.environ.copy()
    environment.pop("RDNA_TEST_MASK", None)
    if backend == "native":
        allocator = "/usr/lib/libjemalloc.so.2"
        if Path(allocator).exists():
            previous = environment.get("LD_PRELOAD", "")
            environment["LD_PRELOAD"] = allocator + (":" + previous if previous else "")
        if explicit_mask:
            environment["RDNA_TEST_MASK"] = "1"
        command = [
            build / "bench", str(positions), str(queries), "23", path, "0",
        ]
    else:
        command = [
            build / "reference", "cpu" if backend == "cpu" else "gpu",
            str(positions), str(queries), "3" if backend == "cpu" else "23", path,
        ]
        if explicit_mask:
            command.append("explicit-mask")

    result = subprocess.run(command, env=environment, check=True, text=True, capture_output=True)
    if backend == "native":
        gpu, wall = map(float, result.stdout.split()[-2:])
        times = {"native_gpu_ms": gpu, "native_wall_ms": wall}
    else:
        wall = float(re.search(r"median_ms=([\d.]+)", result.stdout)[1])
        times = {backend + "_wall_ms": wall}
    return np.fromfile(path, dtype="f4").astype("f8"), times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for positions, queries, explicit_mask in CASES:
        # Alternate the order so neither backend always measures first.
        order = ["stock", "native"] if len(rows) % 2 == 0 else ["native", "stock"]
        if positions <= 2048:
            order.append("cpu")
        outputs, timings, errors = {}, {}, {}
        for backend in order:
            outputs[backend], measured = measure(args.build, args.out, backend, positions, queries, explicit_mask)
            timings.update(measured)
        for reference in order:
            if reference == "native":
                continue
            expected = outputs[reference]
            diff = outputs["native"] - expected
            nmse = float(np.dot(diff, diff) / np.dot(expected, expected))
            errors[reference] = {"nmse": nmse, "max_abs": float(abs(diff).max())}
            if not np.isfinite(nmse) or nmse >= 5e-4:
                raise ValueError((positions, queries, reference, errors[reference]))

        rows.append(dict(kv=positions, queries=queries, explicit_mask=explicit_mask,
                         repetitions=23, **timings, errors=errors))
        print(positions, queries, timings, errors, flush=True)
        (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
