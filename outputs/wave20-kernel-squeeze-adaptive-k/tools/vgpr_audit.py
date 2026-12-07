#!/usr/bin/env python3
import os, re, subprocess

OBJ_DIR = "/home/marco/Projects/llama.cpp-rocm/build/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda"
OBJS = ["mmvq.cu.o", "lightning-indexer.cu.o", "topk-moe.cu.o", "gated_delta_net.cu.o"]
PATS = ["rdna3_mmvq_q5k", "lightning_indexer_kernel_qsa_rows", "rdna3_moe_router_topk_256", "gated_delta_net_rdna3"]

objcopy = "/opt/rocm/llvm/bin/llvm-objcopy" if os.path.exists("/opt/rocm/llvm/bin/llvm-objcopy") else "llvm-objcopy"
readobj = "/opt/rocm/llvm/bin/llvm-readobj" if os.path.exists("/opt/rocm/llvm/bin/llvm-readobj") else "llvm-readobj"

for name in OBJS:
    obj = os.path.join(OBJ_DIR, name)
    tmp = "/tmp/w20_hsaco.bin"
    subprocess.run([objcopy, f"--dump-section=.hip_fatbin={tmp}", obj], check=True)
    data = open(tmp, "rb").read()
    idx = 0
    while True:
        pos = data.find(b"\x7fELF", idx)
        if pos < 0:
            break
        idx = pos + 4
        ep = "/tmp/w20_elf.o"
        open(ep, "wb").write(data[pos:])
        out = subprocess.check_output([readobj, "--notes", ep], text=True, stderr=subprocess.DEVNULL)
        # Split amdhsa.kernels YAML list items cleanly
        m = re.search(r"amdhsa\.kernels:(.*?)amdhsa\.target:", out, re.S)
        if not m:
            continue
        for blk in re.split(r"\n  - ", m.group(1)):
            nm = re.search(r"\.name:\s+(.+)", blk)
            if not nm:
                continue
            kname = nm.group(1).strip()
            if any(p in kname for p in PATS):
                vg = re.search(r"\.vgpr_count:\s+(\d+)", blk)
                sg = re.search(r"\.sgpr_count:\s+(\d+)", blk)
                sp = re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk)
                ld = re.search(r"\.group_segment_fixed_size:\s+(\d+)", blk)
                v = vg.group(1) if vg else "?"
                s = sg.group(1) if sg else "?"
                p = sp.group(1) if sp else "?"
                l = ld.group(1) if ld else "?"
                print(f"{name:24s} VGPR={v:>3s} SGPR={s:>3s} SPILL={p:>4s} LDS={l:>5s} | {kname[:115]}")
