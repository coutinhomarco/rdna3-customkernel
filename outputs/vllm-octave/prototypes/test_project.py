import json
from pathlib import Path
from statistics import median
import gguf
import torch
from iq4_project import project
from vllm_gguf_plugin import ops

names = ['blk.0.attn_gate.weight','blk.0.attn_qkv.weight','blk.1.ffn_down.weight',
         'blk.2.ffn_up.weight','blk.7.attn_output.weight','blk.11.attn_q.weight']
reader = gguf.GGUFReader('/models/Qwen3.8-27B-UD-IQ4_XS.gguf')
weights = {}
for tensor in reader.tensors:
    if tensor.name in names:
        assert tensor.tensor_type == gguf.GGMLQuantizationType.IQ4_XS
        weights[tensor.name] = (torch.from_numpy(tensor.data.copy()).cuda(),int(tensor.shape[0]))
def timing(fn):
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(40):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*25
rows=[]
for tokens in (5,4,1):
    for name in names:
        w,k = weights[name]
        torch.manual_seed(42+tokens)
        x = torch.randn(tokens,k,dtype=torch.bfloat16,device='cuda')
        control=lambda:ops.ggml_mul_mat_vec_a8(w,x,int(gguf.GGMLQuantizationType.IQ4_XS),w.shape[0])
        candidate=lambda:project(x,w)
        a,b=control(),candidate()
        diff=(a.float()-b.float()).abs()
        rel_l2=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(a.float()))
        assert rel_l2<0.001, (name,tokens,rel_l2)
        for _ in range(6):
            control();candidate()
        torch.cuda.synchronize()
        samples={'plugin':[],'wave32':[]}
        for rep in range(6):
            for op,fn in ([('plugin',control),('wave32',candidate)] if rep%2==0 else [('wave32',candidate),('plugin',control)]):
                samples[op].append(timing(fn))
        rows.append(dict(name=name,tokens=tokens,k=k,rows=w.shape[0],
                         max_abs=float(diff.max()),rel_l2=rel_l2,match=float((a==b).float().mean()),
                         samples_us=samples))
        print(name,tokens,rel_l2,median(samples['plugin']),median(samples['wave32']),flush=True)
        Path('/lab/project-results.json').write_text(json.dumps(rows,indent=2)+'\n')
