"""Disassemble the IQ4_XS dot kernels in a compiled mmvq.cu.o without accessing a GPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory


def gfx1100_image(obj):
    data = obj.read_bytes()
    magic = b'__CLANG_OFFLOAD_BUNDLE__'
    if data.count(magic) != 1:
        raise ValueError('Expected one Clang bundle in mmvq.cu.o')
    start = data.index(magic)
    cursor = start + len(magic)
    count, = struct.unpack_from('<Q', data, cursor)
    cursor += 8
    images = []
    for _ in range(count):
        offset, size, name_length = struct.unpack_from('<QQQ', data, cursor)
        cursor += 24
        target = data[cursor:cursor + name_length]
        cursor += name_length
        if target.endswith(b'--gfx1100'):
            images.append(data[start + offset:start + offset + size])
    if len(images) != 1 or not images[0].startswith(b'\x7fELF'):
        raise ValueError('Expected a single gfx1100 ELF image')
    return images[0]


def summarize(assembly):
    ops = []
    encoding = bytearray()
    for line in assembly.splitlines():
        if '//' not in line:
            continue
        text, address = line.split('//', 1)
        match = re.fullmatch(r'\s*[0-9A-F]+: ([0-9A-F]{8}(?: [0-9A-F]{8})*)(?:\s+<[^>]+>)?\s*', address)
        if not match:
            raise ValueError(f'Cannot decode instruction bytes: {line}')
        ops.append(text.strip())
        for word in match[1].split():
            encoding.extend(struct.pack('<I', int(word, 16)))
    start = next(i for i, op in enumerate(ops) if op.startswith(('ds_bpermute_b32', 'v_permlanex16_b32')))
    tail = ops[start:]
    waits = Counter()
    bursts = []
    outstanding = 0
    for op in tail:
        outstanding += op.startswith('ds_bpermute_b32')
        if op.startswith('s_waitcnt') and 'lgkmcnt(' in op:
            waits[int(re.search(r'lgkmcnt\((\d+)\)', op)[1])] += 1
            bursts.append(outstanding)
            outstanding = 0
    if outstanding or ops.count('s_endpgm') != 1:
        raise ValueError('Unexpected end of kernel')
    return {
        'full_instruction_count': len(ops),
        'dot4': sum(op.startswith('v_dot4_i32_i8 ') for op in ops),
        'ds_permutes': sum(bursts),
        'cross_row_permlane': sum(op.startswith('v_permlanex16_b32') for op in tail),
        'dpp_row_xor': sum('row_xmask:' in op for op in tail),
        'dpp_rotate': sum('row_ror:' in op for op in tail),
        'dpp8': sum('dpp8:[' in op for op in tail),
        'lgkm_waits_after_first_permute': dict(sorted(waits.items())),
        'permutes_between_lgkm_waits': bursts,
        'conditional_store_branches': sum(op.startswith('s_cbranch_execz') for op in tail),
        'disassembled_words_sha256': hashlib.sha256(encoding).hexdigest(),
    }


def inspect(obj, llvm, out):
    out.mkdir(parents=True, exist_ok=True)
    blob = gfx1100_image(obj)
    result = {'code_object_sha256': hashlib.sha256(blob).hexdigest(), 'widths': {}}
    with TemporaryDirectory() as tmp:
        image = Path(tmp) / 'mmvq.hsaco'
        image.write_bytes(blob)
        notes = subprocess.check_output([llvm / 'llvm-readobj', '--notes', image], text=True)
        for width in (4, 5):
            symbol = f'_ZN9act_panelL3dotILi{width}EEEvPK12block_iq4_xsPKjPfiii'
            assembly = subprocess.check_output([llvm / 'llvm-objdump', '--mcpu=gfx1100',
                                                '--disassemble-symbols=' + symbol, image], text=True)
            assembly = assembly.replace(str(image), 'mmvq.hsaco')
            (out / f'{width}.asm').write_text(assembly)
            data = summarize(assembly)
            section = notes.split('.name:           ' + symbol + '\n')[1].split('  - .args:')[0]
            keys = ('private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count',
                    'vgpr_count', 'sgpr_count', 'wavefront_size')
            data['metadata'] = {key: int(re.search(r'\.' + key + r':\s+(\d+)', section)[1]) for key in keys}
            result['widths'][width] = data
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('object', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--llvm', type=Path, default=Path('/opt/rocm/llvm/bin'))
    args = parser.parse_args()
    inspect(args.object, args.llvm, args.out)
