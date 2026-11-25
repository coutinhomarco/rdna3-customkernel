"""Check the split-wave FFN reduction on real weights and two activation seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bench", "runtime", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    env = dict(os.environ, LD_LIBRARY_PATH=str(args.runtime.resolve()),
               LD_PRELOAD="/usr/lib/libjemalloc.so.2", GGML_RDNA3_REUSE="3",
               GGML_RDNA3_DECODE="1", GGML_RDNA3_SWIGLU="4")
    for width in (4, 5):
        for seed, modes in ((9241, (0, 4)), (40381, (4, 0))):
            reference = None
            for mode in modes:
                output = args.out / "output.f32"
                proc = subprocess.run([args.bench.resolve(), args.model, output,
                                       str(width), str(seed)], capture_output=True, text=True,
                                      env={**env, "GGML_RDNA3_WAVE_REDUCE": str(mode)})
                if proc.returncode:
                    raise RuntimeError(proc.stderr)
                times = {}
                size = 0
                for line in proc.stdout.splitlines():
                    name, types, a, b, us = line.split()
                    times[name] = dict(types=types, median_us=float(us))
                    size += width * (int(a) + int(b)) * 4
                assert len(times) == 8 and output.stat().st_size == size
                digest = hashlib.sha256(output.read_bytes()).hexdigest()
                if reference is None:
                    reference = digest
                if digest != reference:
                    raise ValueError(f"FFN difference at width {width} with seed {seed}")
                records.append(dict(width=width, seed=seed, mode=mode,
                                    sha256=digest, shapes=times))
            (args.out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
            print(width, seed, "matched", flush=True)

if __name__ == "__main__":
    main()
