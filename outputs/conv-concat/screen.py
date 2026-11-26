"""Compare the convolution input concatenation kernels in forward and reverse order."""
import argparse
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
for name in ("bench", "runtime", "out"):
    p.add_argument("--" + name, type=Path, required=True)
a = p.parse_args()
rows = []
for seed, order in ((71, (0,1,2,3)), (157, (3,2,1,0))):
    for mode in order:
        env = dict(os.environ, GGML_RDNA3_CONV_CONCAT=str(mode), LD_LIBRARY_PATH=str(a.runtime.resolve()),
                   LD_PRELOAD="/usr/lib/libjemalloc.so.2")
        proc = subprocess.run([a.bench.resolve(), str(seed)], env=env, capture_output=True, text=True, check=True)
        cases = []
        for line in proc.stdout.splitlines():
            tokens, channels, padding, nodes, us = line.split()
            cases.append(dict(tokens=int(tokens), channels=int(channels), padding=int(padding),
                              nodes=int(nodes), per_node_us=float(us)))
        assert len(cases) == 5
        rows.append(dict(mode=mode, seed=seed, cases=cases))
        a.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(mode, seed, [r["per_node_us"] for r in cases[:2]], flush=True)
