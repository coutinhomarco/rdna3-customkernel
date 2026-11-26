"""Long-cache split and query grouping screen with native vLLM as the control."""
import json
from pathlib import Path
from statistics import median
import torch
import vllm._C
from vllm.v1.attention.ops import rocm_octave as sq
from octave_five import run

def screen(length):
    block=512
    count=(length+block-1)//block
    cache=torch.empty((count,16,4,block,248),dtype=torch.uint8,device='cuda')[:,3]
    table=torch.randperm(count,device='cuda').int().view(1,-1)
    signs=sq.sign_bits(256).cuda()
    fmt=sq.OctaveFormat.from_cache_dtype('octave_k3v4',256,64)
    for start in range(0,length,512):
        pos=torch.arange(start,min(start+512,length),device='cuda')
        slots=table[0,pos//block].long()*block+pos%block
        k=torch.randn(len(pos),4,256,device='cuda',dtype=torch.bfloat16)
        v=torch.randn_like(k)
        torch.ops._C.octave_cache_store(k,v,cache,slots,signs,signs,fmt.kernel_code)
    q=torch.randn(5,24,256,dtype=torch.bfloat16,device='cuda')
    req=torch.zeros(5,dtype=torch.int32,device='cuda')
    ends=torch.arange(length-4,length+1,dtype=torch.int32,device='cuda')
    ops={}
    outputs={}
    for splits in (25,32,64,96,128,160,192):
        for mode in ('stock','five-w2','five-w4'):
            mid=torch.empty((5,24,splits,258),device='cuda')
            out=torch.empty_like(q)
            def op(mid=mid,out=out,mode=mode,splits=splits):
                if mode=='stock':
                    torch.ops._C.octave_decode(out,q,cache,table,req,ends,mid,signs,signs,
                                              1/16,splits,fmt.kernel_code,4,True)
                else:
                    run(q,cache,table,req,ends,mid,signs,signs,out,1 if mode=='five-w2' else 2)
            ops[(splits,mode)]=op
            op()
            outputs[(splits,mode)]=out
    reference=outputs[(32,'stock')].float()
    data=[]
    for (splits,mode),out in outputs.items():
        error=float(torch.linalg.vector_norm(out.float()-reference)/torch.linalg.vector_norm(reference))
        same_split=outputs[(splits,'stock')]
        delta=float(torch.linalg.vector_norm(out.float()-same_split.float())/torch.linalg.vector_norm(same_split.float()))
        assert error<0.015 and delta<0.015,(length,splits,mode,error,delta)
        data.append(dict(length=length,splits=splits,mode=mode,rel_l2=error,rel_l2_same_split=delta,samples_us=[]))
    for rep in range(5):
        for row in data[::1 if rep%2==0 else -1]:
            op=ops[row['splits'],row['mode']]
            first,last=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            op()
            first.record()
            for _ in range(5):op()
            last.record();last.synchronize()
            row['samples_us'].append(first.elapsed_time(last)*200)
    for row in data:row['median_us']=median(row['samples_us'])
    print(length,'default',data[0]['median_us'],'best',min(data,key=lambda r:r['median_us']),flush=True)
    return data

torch.manual_seed(713)
results=[]
for length in (63200,128000):
    results.extend(screen(length))
    Path('/lab/octave-five-results.json').write_text(json.dumps(results,indent=2)+'\n')
