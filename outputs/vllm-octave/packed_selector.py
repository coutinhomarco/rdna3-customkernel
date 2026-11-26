"""gfx1100 vLLM DFlash2 selector for a 256-wide Q4_K row and top-16 candidates."""
import ctypes
from pathlib import Path
import torch
from vllm.utils.torch_utils import direct_register_custom_op

pointer=ctypes.c_void_p
lib=ctypes.CDLL(str(Path(__file__).with_name('libselector.so')))
launch=lib.score_q4
launch.argtypes=[pointer]*7+[ctypes.c_int]*5+[ctypes.c_int64,pointer]
launch.restype=ctypes.c_int

def fake(pre:torch.Tensor,suc:torch.Tensor,ids:torch.Tensor,unary:torch.Tensor,hidden:torch.Tensor,anchor:torch.Tensor)->torch.Tensor:
    return torch.empty((*ids.shape,ids.shape[-1]),device=ids.device,dtype=torch.float32)

def run(pre:torch.Tensor,suc:torch.Tensor,ids:torch.Tensor,unary:torch.Tensor,hidden:torch.Tensor,anchor:torch.Tensor)->torch.Tensor:
    b,t,k=ids.shape
    if not (k==16 and pre.dtype==suc.dtype==torch.uint8 and pre.shape==suc.shape and pre.shape[1]==144
            and hidden.shape==(b,t,256) and hidden.dtype==torch.bfloat16 and anchor.shape==(b,)
            and ids.dtype in (torch.int32,torch.int64) and anchor.dtype in (torch.int32,torch.int64)
            and unary.shape==ids.shape and pre.is_contiguous() and suc.is_contiguous()):
        raise ValueError('Unexpected packed DFlash2 selector shape or type')
    ids=ids.contiguous(); unary=unary.float().contiguous(); hidden=hidden.contiguous()
    out=fake(pre,suc,ids,unary,hidden,anchor)
    args=[x.data_ptr() for x in (pre,suc,ids,unary,hidden,anchor,out)]
    err=launch(*args,b,t,pre.shape[0],ids.dtype==torch.int64,anchor.dtype==torch.int64,
               anchor.stride(0),torch.cuda.current_stream(ids.device).cuda_stream)
    if err: raise RuntimeError(f'gfx1100 selector HIP error {err}')
    return out

direct_register_custom_op(op_name='rdna3_score_q4',op_func=run,fake_impl=fake)
