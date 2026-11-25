"""Time twelve IQ4_XS shape/width pairs, with two runs per activation layout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
for arg in ('bench', 'control', 'candidate', 'model', 'out'):
    parser.add_argument('--' + arg, required=True, type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
tensor_names = ['blk.0.attn_gate.weight','blk.0.attn_qkv.weight','blk.1.ffn_down.weight',
                'blk.2.ffn_up.weight','blk.7.attn_output.weight','blk.11.attn_q.weight']
records, hashes = [], {}
for mode in (0,1,2,3,4,5,6,7,8,0,8,7,6,5,4,3,2,1,0):
    lib = args.candidate if mode else args.control
    env = {**os.environ, 'LD_LIBRARY_PATH':str(lib.resolve()), 'LD_PRELOAD':'/usr/lib/libjemalloc.so.2',
           'GGML_RDNA3_IQ4_PANEL':str(mode)}
    for width in (4,5):
        output = args.out/'projection.f32'
        p = subprocess.run([args.bench.resolve(),args.model,output,str(width),*tensor_names],env=env,
                           text=True,capture_output=True,check=True)
        result = {}
        for line in p.stdout.splitlines():
            name,kind,k,rows,us=line.split()
            assert kind.lower()=='iq4_xs'
            result[name]=dict(k=int(k),rows=int(rows),microseconds=float(us))
        assert list(result)==tensor_names and output.stat().st_size==sum(width*4*t['rows'] for t in result.values())
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        ref = hashes.setdefault(width, digest)
        records.append(dict(mode=mode,width=width,sha256=digest,identical_to_v3=digest==ref,tensors=result))
        (args.out/'measurements.json').write_text(json.dumps(records,indent=2)+'\n')
        if digest!=ref:
            raise ValueError(f'kernel mode {mode} at width {width} changed the output')
    print(mode, sum(t['microseconds'] for t in result.values()),flush=True)
