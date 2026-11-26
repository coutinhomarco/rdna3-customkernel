"""Call the gfx1100 small-batch IQ4_XS kernel on the current PyTorch stream."""
import ctypes
from pathlib import Path
import torch

_ptr = ctypes.c_void_p
_lib = ctypes.CDLL(str(Path(__file__).with_name('libiq4project.so')))
_project = _lib.iq4_project
_project.argtypes = [_ptr]*4 + [ctypes.c_int]*3 + [_ptr]
_project.restype = ctypes.c_int

def project(x, weight):
    tokens, width = x.shape
    rows = weight.shape[0]
    if not (x.dtype == torch.bfloat16 and weight.dtype == torch.uint8 and
            width % 1024 == 0 and rows % 4 == 0 and 1 <= tokens <= 5 and
            weight.shape == (rows, width//256*136) and x.is_contiguous() and
            weight.is_contiguous() and x.is_cuda and x.device == weight.device):
        raise ValueError('Unexpected IQ4_XS projection input')
    out = x.new_empty((tokens, rows))
    panel = torch.empty((tokens, width//1024, 288), dtype=torch.int32, device=x.device)
    err = _project(weight.data_ptr(), x.data_ptr(), panel.data_ptr(), out.data_ptr(),
                   tokens, width, rows, torch.cuda.current_stream(x.device).cuda_stream)
    if err:
        raise RuntimeError(f'IQ4_XS projection HIP error {err}')
    return out
