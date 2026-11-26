"""Compile a five-query variant of the pinned gfx1100 Octave WMMA kernel."""
from pathlib import Path
import argparse
import subprocess
import tempfile

def build(src, out):
    ref = (src/'octave_decode_wmma_rdna3.cu').read_text()
    shared = (src/'octave_attn.cu').read_text()
    # Keep the upstream device implementation and remove only Torch dispatch.
    body = ref[ref.index('  #include <hip/hip_runtime.h>'):ref.index('// Splits per row group')]
    key = 'constexpr int QG = 4;'
    if body.count(key) != 1:
        raise ValueError('Unexpected upstream kernel revision')
    body = body.replace(key, 'constexpr int QG = 5;')
    sign_end = shared.index('\n}', shared.index('float sign_of(')) + 2
    helpers = shared[shared.index('namespace octave {'):sign_end]
    start = shared.index('template <typename OutT>\n__global__ void __launch_bounds__(256)')
    end = shared.index('// ----------------',start)
    kernel = body + '\n' + helpers + '\n' + shared[start:end] + '\n}\n'
    kernel += Path(__file__).with_name('octave_five_dispatch.hip').read_text()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'octave_five.hip'
        p.write_text(kernel)
        subprocess.run(['hipcc','-O3','--offload-arch=gfx1100','-I',str(src),
                        '-fPIC','-shared',str(p),'-o',str(out)],check=True)

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('attention_sources',type=Path)
    ap.add_argument('output',type=Path)
    arg=ap.parse_args()
    build(arg.attention_sources,arg.output)
