"""Check ordered FP32 reduction trees in a gfx1100 weight projection on the CPU."""
import argparse
import json
import re
from pathlib import Path


def epilogue(text):
    """Follow the unconditional exit from the K-tile loop, skipping the zero-tile case."""
    rows = []
    for line in text.splitlines():
        if '//' in line:
            op, address = line.split('//', 1)
            rows.append((int(address.split(':', 1)[0], 16), op.strip()))
    branches = [(pc, op) for pc, op in rows if op.startswith('s_branch ')]
    if not branches:
        exits = [i for i, (_, op) in enumerate(rows)
                 if op.startswith('s_cbranch_execnz ') and int(op.split()[1]) >= 0x8000]
        if len(exits) != 1:
            raise ValueError('Expected one divergent projection tile loop')
        # All work-items reconverge before the multi-row projections exchange lanes.
        restores = 0
        for i in range(exits[0] + 1, len(rows)):
            op = rows[i][1]
            if op.startswith('s_or_b32 exec_lo, exec_lo, s'):
                restores += 1
                if restores == 2:
                    return [instruction for _, instruction in rows[i + 1:]]
            elif not op.startswith(('s_delay_alu ', 's_nop ')):
                break
        raise ValueError('Unexpected projection loop reconvergence')
    if len(branches) != 1:
        raise ValueError('Unexpected K-tile loop exit')
    pc, op = branches[0]
    target = pc + 4 + 4 * int(op.split()[1])
    return [instruction for address, instruction in rows if address >= target]


def shared_words(op):
    """Return (base register, byte offset, data register) for each 32-bit LDS word."""
    opcode, operands = op.split(' ', 1)
    regs = re.findall(r'v(?:\[\d+:\d+\]|\d+)', operands)
    if 'store' in opcode:
        base, data = regs[0], regs[1:]
    else:
        base, data = regs[-1], regs[:-1]
    expanded = []
    for reg in data:
        pair = re.fullmatch(r'v\[(\d+):(\d+)\]', reg)
        if pair:
            expanded.extend(f'v{i}' for i in range(int(pair[1]), int(pair[2]) + 1))
        else:
            expanded.append(reg)
    offsets = dict(re.findall(r'(offset[01]?):(\d+)', operands))
    if '2addr_b32' in opcode and len(expanded) == 2:
        displacements = [4 * int(offsets.get('offset' + str(i), '0')) for i in range(2)]
    elif opcode.endswith(('b128', 'b32')) and len(expanded) == (4 if opcode.endswith('b128') else 1):
        displacements = [int(offsets.get('offset', '0')) + 4 * i for i in range(len(expanded))]
    else:
        raise ValueError(f'Unsupported shared transfer {op}')
    return [(base, offset, reg) for offset, reg in zip(displacements, expanded)]


def verify(text, columns, output_rows=1, split_gate=False):
    registers = {}
    scalar = {}
    stores = []
    lane_zero_only = False
    undefined = [None] * 32

    def read(name):
        if not re.fullmatch(r'v\d+', name):
            raise ValueError(f'Unexpected vector input {name}')
        return registers.get(name, [(name, lane) for lane in range(32)])

    lane_mask = '63' if split_gate else '31'
    guards = re.findall(r'(?:^\s*v_and_b32_e32|\bv_dual_and_b32) (v\d+), ' + lane_mask
                        + r', v0(?=\s|/)', text, re.MULTILINE)
    lane_ids = [('lane-id', i) for i in range(32)]
    if len(guards) != 1:
        raise ValueError('Expected one work-item mask for the output predicate')
    program = epilogue(text)
    handoff = []
    if split_gate:
        if program.count('s_barrier') != 1:
            raise ValueError('Expected one barrier between the gate and up waves')
        barrier = program.index('s_barrier')
        published = [word for op in program[:barrier] if op.startswith('ds_store') for word in shared_words(op)]
        reads = [i for i, op in enumerate(program) if op.startswith('ds_load')]
        if not published or not reads or min(reads) <= barrier or any(op.startswith('ds_store') for op in program[barrier:]):
            raise ValueError('Gate writes and reads must bracket the barrier')
        observed = [word for i in reads for word in shared_words(program[i])]
        offsets = list(range(0, columns * 4, 4))
        if ([x[:2] for x in published] != [x[:2] for x in observed]
                or [x[1] for x in published] != offsets or len({x[0] for x in published}) != 1):
            raise ValueError('Gate shared-memory slot mismatch')
        if f'v_cmpx_eq_u32_e32 32, {guards[0]}' not in program[barrier:min(reads)]:
            raise ValueError('Expected the paired up-wave leader to load the gate values')
        handoff = offsets
        program = program[:barrier]
    for instruction in program:
        # The two instructions of a VOPD bundle read the same incoming register state.
        writes = {}
        for part in instruction.split(' :: '):
            opcode, _, arguments = part.partition(' ')
            args = re.split(r',\s*|\s+', arguments)
            if opcode in ('v_dual_mov_b32', 'v_mov_b32_e32'):
                dest, src = args
                writes[dest] = read(src) if re.fullmatch(r'v\d+', src) else undefined
            elif opcode in ('v_dual_and_b32', 'v_and_b32_e32') and args[1:] == [lane_mask, 'v0']:
                writes[args[0]] = lane_ids
            elif opcode in ('v_dual_add_f32', 'v_add_f32_e32'):
                dest, a, b = args
                writes[dest] = list(zip(read(a), read(b)))
            elif opcode == 's_mov_b32':
                dest, value = args
                scalar[dest] = int(value, 0) if value.startswith('0x') else None
            elif opcode == 'v_permlanex16_b32':
                if lane_zero_only:
                    raise ValueError('Cross-row instruction after execution mask narrowed')
                dest, src, low, high = args
                values = read(src)
                selector = scalar[low] | (int(high, 0) << 32)
                writes[dest] = [values[((i ^ 16) & 16) | ((selector >> (4 * (i % 16))) & 15)]
                                for i in range(32)]
            elif opcode == 'v_mov_b32_dpp':
                if lane_zero_only:
                    raise ValueError('DPP instruction after execution mask narrowed')
                dest, src, mask, row, bank = args
                if (row, bank) != ('row_mask:0xf', 'bank_mask:0xf') or not mask.startswith('row_xmask:'):
                    raise ValueError(f'Unexpected lane selection {arguments}')
                offset = int(mask.split(':')[1])
                values = read(src)
                writes[dest] = [values[i ^ offset] for i in range(32)]
            elif opcode == 'v_cmpx_eq_u32_e32':
                if args != ['0', guards[0]] or registers.get(guards[0], lane_ids) != lane_ids or lane_zero_only:
                    raise ValueError(f'Unexpected output-lane condition {arguments}')
                lane_zero_only = True
            elif split_gate and opcode.startswith('ds_store'):
                if not lane_zero_only:
                    raise ValueError('Unexpected gate writer')
                stores.extend(read(reg)[0] for _, _, reg in shared_words(part))
            elif opcode == 'global_store_b32':
                if not lane_zero_only:
                    raise ValueError('Unexpected unmasked output store')
                stores.append(read(args[1])[0])
            elif opcode in ('v_ashrrev_i32_e32', 'v_add_co_u32', 'v_add_co_ci_u32_e64',
                            'v_dual_add_nc_u32', 'v_add_nc_u32_e32', 'v_dual_lshlrev_b32', 'v_mul_u32_u24_e32'):
                writes[args[0]] = undefined
            elif opcode == 'v_lshlrev_b64':
                pair = re.fullmatch(r'v\[(\d+):(\d+)\]', args[0])
                if not pair:
                    raise ValueError(f'Expected register pair {args[0]}')
                for idx in range(int(pair[1]), int(pair[2]) + 1):
                    writes[f'v{idx}'] = undefined
            elif split_gate and opcode == 's_or_b32' and args[:2] == ['exec_lo', 'exec_lo']:
                lane_zero_only = False
            elif opcode not in ('s_cbranch_execz', 's_clause', 's_delay_alu', 's_endpgm',
                                's_ashr_i32', 's_lshl_b64', 's_nop', 's_sendmsg', 's_waitcnt'):
                raise ValueError(f'Unexpected epilogue operation {opcode}')
        registers.update(writes)

    # At the root, the last addition is XOR 1. Its inputs have already reduced at XOR 2,4,8,16.
    def tree(register, lane, mask=1):
        if mask == 32:
            return (register, lane)
        return (tree(register, lane, mask * 2), tree(register, lane ^ mask, mask * 2))

    source_registers = []
    for stored in stores:
        first = stored
        for _ in range(5):
            first = first[0]
        register, lane = first
        if lane != 0 or stored != tree(register, 0):
            raise ValueError('Stored FP32 expression differs from the ordered 32-lane XOR tree')
        source_registers.append(register)
    if len(stores) != columns * output_rows or len(set(source_registers)) != columns * output_rows:
        raise ValueError('Expected a distinct input accumulator per stored column')
    result = {'columns': columns, 'input_accumulators_in_store_order': source_registers,
            'ordered_adds_per_stored_value': 31, 'input_lanes_per_stored_value': 32}
    if split_gate:
        result['gate_shared_byte_offsets'] = handoff
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('columns', type=int, choices=(4, 5))
    parser.add_argument('assembly', type=Path)
    parser.add_argument('--output-rows', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--split-gate', action='store_true', help='Check the split SwiGLU gate handoff')
    args = parser.parse_args()
    print(json.dumps(verify(args.assembly.read_text(), args.columns, args.output_rows, args.split_gate), indent=2))
