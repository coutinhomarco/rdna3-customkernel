"""Check fused weighted RMSNorm output buffers and measure synchronized and HIP event times."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess

parser = argparse.ArgumentParser()
for name in ("bench", "observer", "runtime", "out"):
    parser.add_argument("--" + name, type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "LD_LIBRARY_PATH": str(args.runtime.resolve()), "LD_PRELOAD": "/usr/lib/libjemalloc.so.2"}
bench = args.bench.resolve()
records = []
references = {}
for seed, order in ((41, (0,1,2,3,4,5,0)), (97,(0,5,4,3,2,1,0))):
    for mode in order:
        for instrument in (False, True):
            output = args.out / "output.f32"
            trial = {**env, "GGML_RDNA3_RMS_WAVE":str(mode)}
            if instrument:
                trial.update(GGML_CUDA_DISABLE_GRAPHS="1", LD_PRELOAD=env["LD_PRELOAD"]+":"+str(args.observer.resolve()))
            p = subprocess.run([bench, output, str(seed)], env=trial, capture_output=True, text=True, check=True)
            events = [l.split() for l in p.stderr.splitlines() if l.startswith("RMS_EVENT ")]
            assert len(events) == (500 if instrument else 0), (mode,len(events))
            with output.open("rb") as f:
                for index,line in enumerate(p.stdout.splitlines()):
                    k, rows, us = line.split()
                    k,rows = int(k),int(rows)
                    assert (k,rows) == ((5120,4),(5120,5),(4096,4),(4096,5))[index]
                    b = f.read(k*rows*4)
                    assert len(b)==k*rows*4
                    sha = hashlib.sha256(b).hexdigest()
                    ref = references.setdefault((k,rows,seed),sha)
                    r = dict(mode=mode,seed=seed,k=k,rows=rows,instrumented=instrument,sha256=sha,exact=sha==ref)
                    if instrument:
                        e = events[125*index+24:125*(index+1)]
                        assert len(e)==101 and len(set(tuple(a[2:]) for a in e)) == 1
                        r.update(gpu_us=1000*median(float(a[1]) for a in e),symbol=e[0][4],grid=e[0][2],threads=e[0][3])
                        assert ("weighted_rms" in r["symbol"]) == (k==5120 and mode!=0), r
                    else:
                        r["operator_us"]=float(us)
                    records.append(r)
                assert f.read(1) == b""
            (args.out/"runs.json").write_text(json.dumps(records,indent=2)+"\n")
        print(seed,mode,len(records),flush=True)
