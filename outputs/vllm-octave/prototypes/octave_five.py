"""gfx1100 dense Octave K3/V4 verification for one request and five query tokens."""
import ctypes
from pathlib import Path
import torch
ptr=ctypes.c_void_p
lib=ctypes.CDLL(str(Path(__file__).with_name('liboctavefive.so')))
kernel=lib.octave_five
kernel.argtypes=[ptr]*9+[ctypes.c_int]*5+[ctypes.c_int64]*7+[ptr]
kernel.restype=ctypes.c_int

def run(q,cache,table,req,length,partial,ks,vs,out,nsb=2):
    splits=partial.size(2)
    if not (q.shape==(5,24,256) and out.shape==q.shape and q.dtype==out.dtype==torch.bfloat16
            and q.stride(2)==out.stride(2)==1 and cache.dtype==torch.uint8 and cache.ndim==4
            and cache.shape[1]==4 and cache.size(2)%16==0 and cache.shape[-1]==248
            and cache.stride(2)%8==0 and cache.stride(3)==1 and table.ndim==2 and table.size(0)==1
            and table.stride(1)==1 and req.numel()==length.numel()==5 and ks.numel()==vs.numel()==8
            and partial.shape==(5,24,splits,258) and partial.is_contiguous() and partial.dtype==torch.float32
            and all(t.is_contiguous() and t.dtype==torch.int32 for t in (req,length,ks,vs))
            and table.dtype==torch.int32 and all(t.device==q.device for t in (cache,table,req,length,partial,ks,vs,out))):
        raise ValueError('Unexpected gfx1100 Octave verification shape, dtype or stride')
    err=kernel(*(t.data_ptr() for t in (q,cache,table,req,length,partial,ks,vs,out)),
               cache.size(0),cache.size(2),table.size(1),splits,nsb,
               q.stride(0),q.stride(1),*cache.stride()[:3],out.stride(0),out.stride(1),
               torch.cuda.current_stream(q.device).cuda_stream)
    if err: raise RuntimeError(f'Octave verification HIP error {err}')
    return out
