"""Summarize recorded HIP event durations on a fresh long-prefix suffix."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

def category(symbol,api):
    if 'bulk_tile' in symbol or 'flash_attn_ext_f16' in symbol:
        return 'Attention'
    if 'flash_attn_stream_k_fixup' in symbol or 'mergeI' in symbol:
        return 'Attention reductions'
    if 'mul_mat_q' in symbol or 'mul_mat_q_stream_k_fixup' in symbol:
        return 'Quantized matrix–matrix weights'
    if 'mul_mat_vec_q' in symbol or ('rowwave' in symbol and 'project' in symbol):
        return 'Quantized matrix–vector weights'
    if 'dequantize_block' in symbol:
        return 'Block dequantization'
    if 'quantize_' in symbol:
        return 'Activation quantization'
    if 'gated_delta' in symbol:
        return 'Gated delta network'
    if 'rms_norm' in symbol:
        return 'RMSNorm'
    if api.startswith('module') and symbol.startswith('Cijk'):
        return 'Dense matrix multiplication'
    return 'Other kernels'

def aggregate(lines):
    families, formats, apis, symbols = Counter(),Counter(),Counter(),Counter()
    launches=0
    for line in lines:
        value,api,symbol=line.rstrip('\n').split('\t')
        ms=float(value)
        family=category(symbol,api)
        families[family]+=ms;apis[api]+=ms;symbols[symbol]+=ms
        if family.startswith('Quantized matrix–matrix'):
            m=re.search(r'9ggml_type(\d+)E',symbol)
            if m: formats[int(m[1])]+=ms
        launches+=1
    return dict(launches=launches,total_ms=sum(families.values()),family_ms=dict(families),
                weight_matmul_ggml_type_ms=dict(formats),api_ms=dict(apis),symbols_ms=dict(symbols.most_common()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('events',type=Path)
    p.add_argument('summary',type=Path)
    args=p.parse_args()
    opener=gzip.open if args.events.suffix=='.gz' else open
    with opener(args.events,'rt') as stream: result=aggregate(stream)
    args.summary.write_text(json.dumps(result,indent=2)+'\n')
