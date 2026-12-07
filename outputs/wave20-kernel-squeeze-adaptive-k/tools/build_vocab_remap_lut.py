#!/usr/bin/env python3
"""WS-20D: Build frequency-remapped VocabTrim=98304 LUT using true GPT-2 byte-decoded UTF-8.

Strictly excludes heldout_agent_replay.jsonl and bench_p0.py prompts from frequency counting.
Replaces unused CJK/Arabic/Cyrillic/Hangul tokens in [0..98303] with ALL Latin/PT-BR/ASCII/code/math
tokens from [0..248319] + all observed train-split tokens, sorted ascending for GDDR6 locality.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import numpy as np

sys.path.insert(0, "/home/marco/Projects/llama.cpp-rocm/gguf-py")
from gguf import GGUFReader

TARGET_GGUF = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
OUT_BIN = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/vocab_remap_98304.bin"
OUT_META = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/vocab_remap_98304.json"
TRIM_N = 98304
HARVEST_DIRS = [
    "/home/marco/Projects/dflash2-train/harvested",
    "/home/marco/Projects/dflash2-train/harvested_v2",
]
MAGIC = 0xDF190001
N_TAPS = 5
N_EMBD = 2048
DOM_NAMES = {0: "coding", 1: "tool_call", 2: "reasoning", 3: "pt_br"}


def build_gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DEC = build_gpt2_byte_decoder()


def decode_token(s: str) -> str | None:
    try:
        raw = bytes(BYTE_DEC[ch] for ch in s)
        return raw.decode("utf-8")
    except Exception:
        return None


def is_latin_ascii_pt_math(s: str) -> bool:
    dec = decode_token(s)
    if dec is None:
        return False
    for ch in dec:
        cp = ord(ch)
        if cp <= 0x024F:  # ASCII + Latin-1 Supplement (all PT-BR accents!) + Latin Extended
            continue
        if 0x2000 <= cp <= 0x23FF:  # punctuation, arrows, math operators, box/tech symbols
            continue
        return False
    return True


def main() -> None:
    print("Loading target tokenizer from GGUF...", flush=True)
    reader = GGUFReader(TARGET_GGUF, "r")
    tokens_str = list(reader.fields["tokenizer.ggml.tokens"].contents())
    n_vocab = len(tokens_str)

    # Audit how many tokens in [0..98303] vs [0..248319] are true Latin/ASCII/PT-BR/math
    latin_flags = np.array([is_latin_ascii_pt_math(s) for s in tokens_str], dtype=bool)
    print(f"Vocab={n_vocab} | True Latin/ASCII/PT-BR/math: total={int(latin_flags.sum())}, <98304={int(latin_flags[:TRIM_N].sum())}, >=98304={int(latin_flags[TRIM_N:].sum())}", flush=True)

    train_counts = np.zeros(n_vocab, dtype=np.int64)
    dom_val = {d: np.zeros(n_vocab, dtype=np.int64) for d in DOM_NAMES}

    for hdir in HARVEST_DIRS:
        idx_path = os.path.join(hdir, "index.jsonl")
        if not os.path.exists(idx_path):
            continue
        entries = [json.loads(ln) for ln in open(idx_path) if ln.strip()]
        for e in entries:
            sp = os.path.join(hdir, e["shard"])
            with open(sp, "rb") as f:
                f.seek(e["offset"])
                raw = f.read(e["bytes"])
            magic, sample_id, dom_id, split_id, pos_start, win_len, n_sup, top_k = struct.unpack_from("<8I", raw, 0)
            assert magic == MAGIC
            off = 32
            toks = np.frombuffer(raw, dtype=np.int32, count=win_len, offset=off)
            off += win_len * 4 + win_len + win_len * N_TAPS * N_EMBD * 2
            sup_pos = np.frombuffer(raw, dtype=np.uint32, count=n_sup, offset=off)
            sup_toks = toks[sup_pos]
            sup_toks = sup_toks[(sup_toks >= 0) & (sup_toks < n_vocab)]
            if split_id == 0:
                np.add.at(train_counts, sup_toks, 1)
            elif dom_id in dom_val:
                np.add.at(dom_val[dom_id], sup_toks, 1)

    selected = set()
    # Tier 0: keep all core low-ID merges (< 16384, incl. all partial UTF-8 prefixes like 618 ' —'/' –') + special tokens
    for tid in range(min(16384, n_vocab)):
        selected.add(tid)
    for tid, s in enumerate(tokens_str):
        if s.startswith("<|") and s.endswith("|>"):
            selected.add(tid)

    # Also keep any partial UTF-8 Latin/punctuation byte-prefix tokens in [16384..TRIM_N)
    for tid in range(16384, TRIM_N):
        if decode_token(tokens_str[tid]) is None:
            try:
                raw = bytes(BYTE_DEC[ch] for ch in tokens_str[tid])
                if any(b in (0xC2, 0xC3, 0xE2) for b in raw):
                    selected.add(tid)
            except Exception:
                pass

    # Tier 1: ALL tokens observed in train split across coding/tool_call/reasoning/pt_br
    for tid in np.flatnonzero(train_counts > 0).tolist():
        selected.add(int(tid))

    # Tier 2: STRICT SUPERSET of all true Latin/ASCII/PT-BR/code/math tokens < 98304 FIRST,
    # then replace the evicted non-Latin (CJK/Arabic/Cyrillic/Hangul/Thai) slots with the
    # highest-frequency (lowest BPE merge ID >= 98304) true Latin/ASCII/PT-BR/code tokens!
    pt_promoted = 0
    latin_added = 0
    for tid in range(n_vocab):
        if len(selected) >= TRIM_N:
            break
        if tid not in selected and latin_flags[tid]:
            selected.add(tid)
            latin_added += 1
            if tid >= TRIM_N:
                pt_promoted += 1

    # Tier 3: Backfill any remaining slots in ascending BPE order
    backfill = 0
    for tid in range(n_vocab):
        if len(selected) >= TRIM_N:
            break
        if tid not in selected:
            selected.add(tid)
            backfill += 1

    lut = np.array(sorted(selected), dtype=np.int32)
    assert len(lut) == TRIM_N
    in_lut = np.zeros(n_vocab, dtype=bool)
    in_lut[lut] = True

    print(f"LUT built: len={len(lut)}, pt_promoted={pt_promoted}, latin_added={latin_added}, backfill={backfill}", flush=True)
    print(f"  IDs < 98304 kept: {int((lut < TRIM_N).sum())} | IDs >= 98304 promoted: {int((lut >= TRIM_N).sum())}", flush=True)

    stats = {}
    for d, name in DOM_NAMES.items():
        cnt = dom_val[d]
        tot = int(cnt.sum())
        if tot == 0:
            continue
        raw_oov = int(cnt[TRIM_N:].sum())
        lut_oov = int(cnt[~in_lut].sum())
        stats[name] = {
            "val_tokens": tot,
            "raw_oov_pct": round(100.0 * raw_oov / tot, 4),
            "lut_oov_pct": round(100.0 * lut_oov / tot, 4),
        }
        print(f"  Val [{name:10s}] n={tot:7d}: raw id<98304 OOV={stats[name]['raw_oov_pct']:6.3f}% -> remap OOV={stats[name]['lut_oov_pct']:6.3f}%", flush=True)

    lut.tofile(OUT_BIN)
    meta = {
        "trim_n": TRIM_N,
        "n_vocab": n_vocab,
        "true_latin_total": int(latin_flags.sum()),
        "pt_promoted": pt_promoted,
        "ids_below_98304": int((lut < TRIM_N).sum()),
        "ids_promoted_ge_98304": int((lut >= TRIM_N).sum()),
        "val_oov": stats,
        "out_bin": OUT_BIN,
    }
    json.dump(meta, open(OUT_META, "w"), indent=2)
    print(f"Saved LUT to {OUT_BIN} ({os.path.getsize(OUT_BIN)} bytes)", flush=True)


if __name__ == "__main__":
    main()
