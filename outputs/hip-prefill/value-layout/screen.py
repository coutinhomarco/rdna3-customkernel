"""Time the control and five V tile layouts, comparing every FP32 output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--explicit-causal", action="store_true", help="Use a stored causal mask in the unbiased cases")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    cases = [(4099, 129, False, False), (4099, 129, True, True),
             (8448, 256, True, False), (32768, 256, True, True),
             (123136, 256, True, False), (131072, 256, True, True),
             (63232, 512, True, False), (65536, 512, False, True)]
    for n, queries, head_major, bias in cases:
        path = args.out / "value.f32"
        env = {k:v for k,v in os.environ.items() if k not in ("RDNA_HEAD_MAJOR", "RDNA_TEST_MASK", "RDNA_EMPTY_ROW", "RDNA_CAUSAL_BIAS")}
        env["GGML_RDNA3_PREFILL"] = "12"
        if head_major:
            env["RDNA_HEAD_MAJOR"] = "1"
        if args.explicit_causal and not bias:
            env.update(RDNA_TEST_MASK="1", RDNA_CAUSAL_BIAS="1")
        if bias:
            env.update(RDNA_TEST_MASK="1", RDNA_EMPTY_ROW="1")
        r = subprocess.run([args.bench.resolve(), str(n), str(queries), "9", path, "0"],
                           text=True, capture_output=True, env=env, check=True)
        rounds = []
        for line in r.stdout.splitlines():
            index, mode, dim, q, ms, wall = line.split()
            assert int(dim) == n and int(q) == queries
            data = Path(str(path) + "." + index).read_bytes()
            array = np.frombuffer(data, "<f4").reshape(queries, 24, 256)
            assert np.isfinite(array).all() and (not bias or (array[-1] == 0).all())
            digest = hashlib.sha256(data).hexdigest()
            assert not rounds or digest == rounds[0]["sha256"], (n, queries, mode)
            rounds.append(dict(mode=int(mode), gpu_ms=float(ms), wall_ms=float(wall), sha256=digest))
        assert [r["mode"] for r in rounds] == [0,1,2,3,4,5,0,5,4,3,2,1,0]
        rows.append(dict(n=n, queries=queries, head_major=head_major, bias=bias, explicit_causal=args.explicit_causal and not bias, rounds=rounds))
        (args.out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(n, [round(np.median([r["gpu_ms"] for r in rounds if r["mode"] == i]),3) for i in range(6)], flush=True)

if __name__ == "__main__":
    main()
