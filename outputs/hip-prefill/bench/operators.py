"""Compare gfx1100 prefill with stock HIP and sampled float64 CPU attention."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
for key in ('reference64', 'bench', 'runtime', 'out'):
    parser.add_argument('--' + key, type=Path, required=True)
parser.add_argument('--modes', type=int, nargs='+', default=[0, 3, 12, 17, 18, 18, 17, 12, 3, 0])
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
records = []
for kv, queries in [(4099,129), (32768,256), (131072,256), (65536,512)]:
    for biased in (False, True):
        ref_file = args.out / 'reference.f64'
        subprocess.run([args.reference64.resolve(), str(kv), str(queries), str(int(biased)), ref_file], check=True)
        reference = np.fromfile(ref_file, 'f8').reshape(6, 3, 256)
        for mode in args.modes:
            output = args.out / 'operator.f32'
            env = {**os.environ, 'GGML_RDNA3_DECODE':'1', 'GGML_RDNA3_PREFILL':str(mode),
                   'HEAD_MAJOR':'1', 'MASK_EMPTY':'1', 'LD_LIBRARY_PATH':str(args.runtime.resolve()),
                   'LD_PRELOAD':'/usr/lib/libjemalloc.so.2'}
            cmd = [args.bench.resolve(), 'hip', str(kv), str(queries), '13', output]
            if biased:
                cmd.append('explicit-mask')
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            if ('attention:' in proc.stderr) != bool(mode):
                raise RuntimeError(proc.stderr)
            values = np.fromfile(output, 'f4').reshape(queries, 24, 256)
            selected = values[[0,1,queries//3,queries//2,queries-2,queries-1]][:,[0,7,23]]
            if not np.isfinite(values[:-1]).all() or (mode and not (values[-1] == 0).all()):
                raise ValueError('invalid attention output')
            delta = selected[:-1].astype('f8') - reference[:-1]
            records.append({'kv':kv, 'queries':queries, 'biased_mask':biased, 'mode':mode,
                            'median_ms':float(re.search(r'median_ms=([\d.]+)', proc.stdout)[1]),
                            'sample_nmse':float(np.sum(delta**2)/np.sum(reference[:-1]**2)),
                            'sample_max_error':float(np.abs(delta).max())})
            (args.out/'results.json').write_text(json.dumps(records, indent=2)+'\n')
