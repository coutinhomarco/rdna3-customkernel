#!/usr/bin/env python3
"""Tokenize onpolicy_rollouts_v2.jsonl into harvest_manifest_v2.bin using dflash2_harvest."""
from __future__ import annotations

import json
import os
import random
import struct
import subprocess
from collections import Counter

MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
HARVEST_BIN = "/home/marco/Projects/dflash2-train/harvester/dflash2_harvest"
IN_JSONL = "/home/marco/Projects/dflash2-train/data/onpolicy_rollouts_v2.jsonl"
OUT_BIN = "/home/marco/Projects/dflash2-train/data/harvest_manifest_v2.bin"


def batch_tokenize(strings: list[str], tmp_dir: str) -> list[list[int]]:
    in_bin = os.path.join(tmp_dir, "tok2_in.bin")
    out_bin = os.path.join(tmp_dir, "tok2_out.bin")
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<I", len(strings)))
        for s in strings:
            b = s.encode("utf-8", errors="ignore")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
    subprocess.run(
        [HARVEST_BIN, "--mode", "tokenize", "--model", MODEL_TGT, "--in", in_bin, "--out", out_bin],
        check=True,
    )
    res: list[list[int]] = []
    with open(out_bin, "rb") as f:
        n_items = struct.unpack("<I", f.read(4))[0]
        assert n_items == len(strings)
        for _ in range(n_items):
            nt = struct.unpack("<I", f.read(4))[0]
            toks = list(struct.unpack(f"<{nt}i", f.read(4 * nt))) if nt > 0 else []
            res.append(toks)
    os.remove(in_bin)
    os.remove(out_bin)
    return res


def main() -> None:
    recs = [json.loads(ln) for ln in open(IN_JSONL) if ln.strip()]
    recs = [r for r in recs if r.get("completion") and len(r["completion"]) >= 40]
    flat = []
    for r in recs:
        flat.append(r["prompt"])
        flat.append(r["completion"])
    toks_all = batch_tokenize(flat, os.path.dirname(OUT_BIN))

    out_recs = []
    dom_cnt = Counter()
    spl_cnt = Counter()
    tot_prefill = 0
    tot_sup = 0
    long_cnt = 0

    for i, r in enumerate(recs):
        pt = toks_all[2 * i]
        ct = toks_all[2 * i + 1]
        toks = pt + ct
        mask = [0] * len(pt) + [1] * len(ct)
        if len(toks) > 14336:
            toks = toks[-14336:]
            mask = mask[-14336:]
        if sum(mask) < 16:
            continue
        out_recs.append((10000 + i, int(r["domain"]), int(r["split"]), toks, mask))
        dom_cnt[int(r["domain"])] += 1
        spl_cnt[int(r["split"])] += 1
        tot_prefill += len(toks)
        tot_sup += sum(mask)
        if len(toks) >= 4096:
            long_cnt += 1

    random.Random(123).shuffle(out_recs)
    with open(OUT_BIN, "wb") as f:
        f.write(struct.pack("<I", len(out_recs)))
        for sid, dom, spl, toks, mask in out_recs:
            f.write(struct.pack("<4I", sid, dom, spl, len(toks)))
            f.write(struct.pack(f"<{len(toks)}i", *toks))
            f.write(bytes(mask))

    print(f"Wrote {OUT_BIN}: {len(out_recs)} samples | prefill={tot_prefill:,} | sup={tot_sup:,} | long(>=4K)={long_cnt}")
    print(f"  domains={dict(sorted(dom_cnt.items()))} | splits={dict(sorted(spl_cnt.items()))}")


if __name__ == "__main__":
    main()
