"""Check the FP32 addition tree in a gfx1100 native-reduction disassembly on the CPU."""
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
    if len(branches) != 1:
        raise ValueError('Unexpected K-tile loop exit')
    pc, op = branches[0]
    target = pc + 4 + 4 * int(op.split()[1])
    return [instruction for address, instruction in rows if address >= target]


def verify(text, columns):
    registers = {}
    scalar = {}
    stores = []
    lane_zero_only = False
    undefined = [None] * 32

    def read(name):
        if not re.fullmatch(r'v\d+', name):
            raise ValueError(f'Unexpected vector input {name}')
        return registers.get(name, [(name, lane) for lane in range(32)])

    guards = re.findall(r'^\s*v_and_b32_e32 (v\d+), 31, v0\s*//', text, re.MULTILINE)
    if len(guards) != 1:
        raise ValueError('Expected the lane ID to be the low five bits of the work-item ID')
    for instruction in epilogue(text):
        # The two instructions of a VOPD bundle read the same incoming register state.
        writes = {}
        for part in instruction.split(' :: '):
            opcode, _, arguments = part.partition(' ')
            args = re.split(r',\s*|\s+', arguments)
            if opcode in ('v_dual_mov_b32', 'v_mov_b32_e32'):
                dest, src = args
                writes[dest] = read(src)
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
                if args != ['0', guards[0]] or guards[0] in registers or lane_zero_only:
                    raise ValueError(f'Unexpected output-lane condition {arguments}')
                lane_zero_only = True
            elif opcode == 'global_store_b32':
                if not lane_zero_only:
                    raise ValueError('Unexpected unmasked output store')
                stores.append(read(args[1])[0])
            elif opcode in ('v_ashrrev_i32_e32', 'v_add_co_u32', 'v_add_co_ci_u32_e64'):
                writes[args[0]] = undefined
            elif opcode == 'v_lshlrev_b64':
                pair = re.fullmatch(r'v\[(\d+):(\d+)\]', args[0])
                if not pair:
                    raise ValueError(f'Expected register pair {args[0]}')
                for idx in range(int(pair[1]), int(pair[2]) + 1):
                    writes[f'v{idx}'] = undefined
            elif opcode not in ('s_cbranch_execz', 's_clause', 's_delay_alu', 's_endpgm',
                                's_ashr_i32', 's_lshl_b64'):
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
    if len(stores) != columns or len(set(source_registers)) != columns:
        raise ValueError('Expected a distinct input accumulator per stored column')
    return {'columns': columns, 'input_accumulators_in_store_order': source_registers,
            'ordered_adds_per_stored_value': 31, 'input_lanes_per_stored_value': 32}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('columns', type=int, choices=(4, 5))
    parser.add_argument('assembly', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.assembly.read_text(), args.columns), indent=2))
