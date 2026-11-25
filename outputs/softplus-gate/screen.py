"""Measure and check the add, softplus and multiply graph on real decode shapes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
for option in ("bench","runtime","observer","out"):
    parser.add_argument("--"+option,type=Path,required=True)
args=parser.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
reference={}
records=[]
env={**os.environ,"LD_LIBRARY_PATH":str(args.runtime.resolve()),"LD_PRELOAD":"/usr/lib/libjemalloc.so.2"}
for seed,order in ((83,(0,1,2,0)),(73,(0,2,1,0))):
    for mode in order:
        for profile in (False, True):
            output=args.out/"gate.f32"
            trial={**env,"GGML_RDNA3_SOFTPLUS_GATE":str(mode)}
            if profile:
                trial.update(GGML_CUDA_DISABLE_GRAPHS="1",LD_PRELOAD=env["LD_PRELOAD"]+":"+str(args.observer.resolve()))
            run=subprocess.run([args.bench.resolve(),output, str(seed)],env=trial,text=True,capture_output=True,check=True)
            events={}
            current=None
            for line in run.stderr.splitlines():
                if line.startswith("GATE_CASE "):
                    current=tuple(map(int,line.split()[1:]))
                    events[current]=[]
                elif line.startswith("GATE_EVENT ") and current:
                    _,ms,grid,block,symbol=line.split()
                    events[current].append((symbol,float(ms)))
            with output.open("rb") as f:
                for line in run.stdout.splitlines():
                    head,tokens,stride,expose,us=line.split()
                    shape=tuple(map(int,(head,tokens,stride,expose)))
                    h,t,s,ex=shape
                    n=h*t*4*(1+ex)
                    data=f.read(n);assert len(data)==n
                    sha=hashlib.sha256(data).hexdigest()
                    equal=reference.setdefault((seed,shape),sha)==sha
                    r={"mode":mode,"seed":seed,"heads":h,"tokens":t,"stride":s,"exposed":bool(ex),"sha256":sha,"exact":equal}
                    if profile:
                        samples=events[shape]
                        assert len(samples)>0 and len(samples)%123==0, (mode,shape,len(samples))
                        count=len(samples)//123
                        pattern=[k for k,_ in samples[:count]]
                        assert all(k==pattern[i%count] for i,(k,_) in enumerate(samples))
                        fused=any("softplus_gate" in k for k in pattern)
                        assert fused==(h==48 and t in (4,5) and ex==0 and mode!=0), (mode,shape,pattern)
                        r.update(kernels=pattern, gpu_us=1000*median(sum(v for _,v in samples[i:i+count])
                                        for i in range(22*count,len(samples),count)))
                    else:
                        r["operator_us"]=float(us)
                    records.append(r)
                assert not f.read(1)
            assert len(events)==7
            (args.out/"runs.json").write_text(json.dumps(records,indent=2)+"\n")
        print(seed,mode,len(records),flush=True)
