#!/usr/bin/env python3
"""Build the Wave 19 harvesting manifest combining:
  1. Pure on-policy UD-IQ3_S greedy rollouts (onpolicy_rollouts.jsonl)
  2. Real multi-turn coding-agent trajectories (~/.omp + ~/.codex), strict session-level 95/5 split

Uses dflash2_harvest --mode tokenize (exact GGUF tokenizer) to generate token IDs and
turn-aligned loss masks, writing:
  - /home/marco/Projects/dflash2-train/data/harvest_manifest.bin
  - /home/marco/Projects/dflash2-train/data/heldout_agent_replay.jsonl  (for WS-19D live benchmark)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import struct
import subprocess
from collections import Counter
from typing import Any

MODEL_TGT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
HARVEST_BIN = "/home/marco/Projects/dflash2-train/harvester/dflash2_harvest"

# Strict anti-leakage filters matching bench_p0.py
FORBIDDEN_SUBSTRINGS = [
    "lock-free ring buffer (SPSC)",
    "p^2 - 1 is divisible by 24",
    "try_push_move(T&& item)",
    "largura de banda de memória, como o decodificador especulativo DFlash2",
    "inspect a Linux server's CPU, memory, disk I/O, GPU VRAM, systemd services",
]


def is_forbidden(text: str) -> bool:
    return any(s in text for s in FORBIDDEN_SUBSTRINGS)


def session_split(path: str) -> int:
    """Deterministic 95% train (0) / 5% val (1) split by session file path."""
    h = int(hashlib.sha256(path.encode("utf-8")).hexdigest()[:8], 16)
    return 1 if (h % 20 == 0) else 0


def parse_omp_session(path: str) -> list[tuple[str, str, bool]]:
    """Return list of (role, formatted_segment, is_supervised)."""
    turns: list[tuple[str, str, bool]] = []
    try:
        with open(path, "r", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if obj.get("type") != "message":
                    continue
                msg = obj.get("message")
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role", "")
                content = msg.get("content")
                if role == "user":
                    txt = ""
                    if isinstance(content, str):
                        txt = content
                    elif isinstance(content, list):
                        parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                        txt = "\n".join(p for p in parts if p)
                    txt = txt.strip()
                    if txt:
                        if len(txt) > 12000:
                            txt = txt[:12000] + "\n...[truncated]"
                        turns.append(("user", f"<|im_start|>user\n{txt}<|im_end|>\n", False))
                elif role == "toolResult":
                    txt = ""
                    if isinstance(content, str):
                        txt = content
                    elif isinstance(content, list):
                        parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                        txt = "\n".join(p for p in parts if p)
                    txt = txt.strip()
                    if txt:
                        if len(txt) > 6000:
                            txt = txt[:6000] + "\n...[truncated]"
                        tname = msg.get("toolName", "tool")
                        turns.append(("tool", f"<|im_start|>user\n<tool_response name=\"{tname}\">\n{txt}\n</tool_response><|im_end|>\n", False))
                elif role == "assistant":
                    think_parts = []
                    body_parts = []
                    if isinstance(content, str):
                        body_parts.append(content)
                    elif isinstance(content, list):
                        for c in content:
                            if not isinstance(c, dict):
                                continue
                            ct = c.get("type")
                            if ct == "thinking" and c.get("thinking"):
                                think_parts.append(str(c["thinking"]))
                            elif ct == "text" and c.get("text"):
                                body_parts.append(str(c["text"]))
                            elif ct == "toolCall":
                                tc = {"name": c.get("name", ""), "arguments": c.get("arguments", {})}
                                body_parts.append(f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call>")
                    think_s = "\n".join(p.strip() for p in think_parts if p.strip())
                    body_s = "\n".join(p.strip() for p in body_parts if p.strip())
                    if not think_s and not body_s:
                        continue
                    if len(think_s) > 3000:
                        think_s = think_s[:3000]
                    if len(body_s) > 8000:
                        body_s = body_s[:8000]
                    if think_s:
                        hdr = "<|im_start|>assistant\n<think>\n"
                        sup = f"{think_s}\n</think>\n{body_s}<|im_end|>\n"
                    else:
                        hdr = "<|im_start|>assistant\n<think>\n</think>\n"
                        sup = f"{body_s}<|im_end|>\n"
                    turns.append(("asst_hdr", hdr, False))
                    turns.append(("asst_body", sup, True))
    except OSError:
        return []
    return turns


def parse_codex_session(path: str) -> list[tuple[str, str, bool]]:
    turns: list[tuple[str, str, bool]] = []
    try:
        with open(path, "r", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if obj.get("type") != "response_item":
                    continue
                p = obj.get("payload")
                if not isinstance(p, dict):
                    continue
                pt = p.get("type")
                role = p.get("role")
                if pt == "message" and role == "user":
                    content = p.get("content", [])
                    parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("text")]
                    txt = "\n".join(parts).strip()
                    if txt:
                        if len(txt) > 10000:
                            txt = txt[:10000] + "\n...[truncated]"
                        turns.append(("user", f"<|im_start|>user\n{txt}<|im_end|>\n", False))
                elif pt == "message" and role == "assistant":
                    content = p.get("content", [])
                    parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("text")]
                    txt = "\n".join(parts).strip()
                    if txt:
                        if len(txt) > 8000:
                            txt = txt[:8000]
                        turns.append(("asst_hdr", "<|im_start|>assistant\n<think>\n</think>\n", False))
                        turns.append(("asst_body", f"{txt}<|im_end|>\n", True))
                elif pt in ("custom_tool_call", "function_call"):
                    name = p.get("name", "")
                    inp = p.get("input") or p.get("arguments") or ""
                    if isinstance(inp, str) and len(inp) > 4000:
                        inp = inp[:4000]
                    tc = {"name": name, "arguments": inp}
                    turns.append(("asst_hdr", "<|im_start|>assistant\n<think>\n</think>\n", False))
                    turns.append(("asst_body", f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call><|im_end|>\n", True))
                elif pt in ("custom_tool_call_output", "function_call_output"):
                    out = p.get("output", "")
                    if isinstance(out, list):
                        out = "\n".join(c.get("text", "") for c in out if isinstance(c, dict) and c.get("text"))
                    out = str(out).strip()
                    if out:
                        if len(out) > 6000:
                            out = out[:6000] + "\n...[truncated]"
                        turns.append(("tool", f"<|im_start|>user\n<tool_response>\n{out}\n</tool_response><|im_end|>\n", False))
    except OSError:
        return []
    return turns


def batch_tokenize(strings: list[str], tmp_dir: str) -> list[list[int]]:
    in_bin = os.path.join(tmp_dir, "tok_in.bin")
    out_bin = os.path.join(tmp_dir, "tok_out.bin")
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
            if nt > 0:
                toks = list(struct.unpack(f"<{nt}i", f.read(4 * nt)))
            else:
                toks = []
            res.append(toks)
    os.remove(in_bin)
    os.remove(out_bin)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="/home/marco/Projects/dflash2-train/data/onpolicy_rollouts.jsonl")
    ap.add_argument("--out-manifest", default="/home/marco/Projects/dflash2-train/data/harvest_manifest.bin")
    ap.add_argument("--out-replay", default="/home/marco/Projects/dflash2-train/data/heldout_agent_replay.jsonl")
    ap.add_argument("--max-agent-windows", type=int, default=420)
    ap.add_argument("--max-seq-len", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    data_dir = os.path.dirname(args.out_manifest)
    os.makedirs(data_dir, exist_ok=True)

    # Raw sample records: (domain_id, split_id, list[(text_seg, is_sup)], source_tag)
    raw_samples: list[tuple[int, int, list[tuple[str, bool]], str]] = []
    replay_prompts: list[dict[str, Any]] = []

    # 1. Load 100% on-policy UD-IQ3_S rollouts
    n_op = 0
    if os.path.exists(args.rollouts):
        with open(args.rollouts, "r") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                prompt = rec["prompt"]
                comp = rec["completion"]
                if not comp or len(comp) < 40 or is_forbidden(prompt):
                    continue
                raw_samples.append(
                    (
                        int(rec["domain"]),
                        int(rec["split"]),
                        [(prompt, False), (comp, True)],
                        f"onpolicy:{rec['id']}",
                    )
                )
                n_op += 1
    print(f"Loaded {n_op} on-policy rollouts")

    # 2. Load real multi-turn coding-agent sessions (~/.omp + ~/.codex)
    omp_files = sorted(glob.glob(os.path.expanduser("~/.omp/agent/sessions/**/*.jsonl"), recursive=True))
    codex_files = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/**/*.jsonl"), recursive=True))
    all_sessions = [("omp", p) for p in omp_files] + [("codex", p) for p in codex_files]
    rng.shuffle(all_sessions)

    agent_candidates: list[tuple[int, int, list[tuple[str, bool]], str]] = []
    for kind, path in all_sessions:
        turns = parse_omp_session(path) if kind == "omp" else parse_codex_session(path)
        if len(turns) < 4:
            continue
        split = session_split(path)
        # Find indices of assistant body turns with >= 160 chars
        asst_idxs = [i for i, (_, txt, sup) in enumerate(turns) if sup and len(txt) >= 160]
        if not asst_idxs:
            continue

        # Save 1 held-out prompt for WS-19D live coding-agent replay benchmark from val sessions
        if split == 1 and len(replay_prompts) < 12:
            for pick_i in asst_idxs:
                prefix_txt = "".join(t[1] for t in turns[:pick_i])
                if 800 <= len(prefix_txt) <= 36000 and not is_forbidden(prefix_txt):
                    replay_prompts.append(
                        {
                            "source": os.path.basename(path),
                            "kind": kind,
                            "prompt": prefix_txt,
                        }
                    )
                    break

        # Sample up to 3 windows per session at varying conversation depths (early, mid, late)
        chosen = []
        if len(asst_idxs) <= 3:
            chosen = asst_idxs
        else:
            chosen = [asst_idxs[0], asst_idxs[len(asst_idxs) // 2], asst_idxs[-1]]

        for end_idx in chosen:
            # Build segments up to end_idx (inclusive), capping char length ~72K chars (~18-20K tokens)
            segs = []
            tot_chars = 0
            # Include trailing 2-4 turns supervised when close together, earlier turns unsupervised
            start_idx = end_idx
            while start_idx > 0 and tot_chars < 68000:
                seg_txt = turns[start_idx][1]
                tot_chars += len(seg_txt)
                start_idx -= 1
            window_turns = turns[start_idx : end_idx + 1]
            # Only supervise assistant bodies within the last ~6000 chars (inside the trailing 2560-token save window!)
            tail_chars = 0
            for idx_rev in range(len(window_turns) - 1, -1, -1):
                role, txt, sup = window_turns[idx_rev]
                if is_forbidden(txt):
                    segs = []
                    break
                mark_sup = sup and (tail_chars < 6000)
                segs.append((txt, mark_sup))
                tail_chars += len(txt)
            if not segs:
                continue
            segs.reverse()
            # Classify tool-call vs coding-agent based on presence of <tool_call> in supervised tail
            sup_text = "".join(t for t, s in segs if s)
            dom = 1 if "<tool_call>" in sup_text else 0
            agent_candidates.append((dom, split, segs, f"{kind}:{os.path.basename(path)}@{end_idx}"))

    rng.shuffle(agent_candidates)
    # Keep all val candidates up to 30, and up to max_agent_windows train candidates
    agent_val = [x for x in agent_candidates if x[1] == 1][:30]
    agent_trn = [x for x in agent_candidates if x[1] == 0][: args.max_agent_windows]
    raw_samples.extend(agent_trn)
    raw_samples.extend(agent_val)
    print(f"Selected {len(agent_trn)} train + {len(agent_val)} val real coding-agent windows (from {len(agent_candidates)} total)")

    # Save held-out live replay prompts for WS-19D
    with open(args.out_replay, "w") as f:
        for rp in replay_prompts:
            f.write(json.dumps(rp, ensure_ascii=False) + "\n")
    print(f"Saved {len(replay_prompts)} held-out coding-agent replay prompts to {args.out_replay}")

    # Flatten all text segments and tokenize in one fast C++ call
    flat_strings: list[str] = []
    sample_slices: list[tuple[int, int]] = []
    for _, _, segs, _ in raw_samples:
        beg = len(flat_strings)
        for txt, _ in segs:
            flat_strings.append(txt)
        sample_slices.append((beg, len(flat_strings)))

    print(f"Tokenizing {len(flat_strings)} segments across {len(raw_samples)} samples...")
    tok_lists = batch_tokenize(flat_strings, data_dir)

    # Assemble final tokenized samples & write binary manifest
    final_records = []
    dom_counts = Counter()
    split_counts = Counter()
    total_toks = 0
    total_sup = 0
    long_ctx_count = 0

    for sid, ((dom, split, segs, tag), (beg, end)) in enumerate(zip(raw_samples, sample_slices)):
        toks: list[int] = []
        mask: list[int] = []
        for (_, is_sup), seg_toks in zip(segs, tok_lists[beg:end]):
            toks.extend(seg_toks)
            mask.extend([1 if is_sup else 0] * len(seg_toks))
        if len(toks) > args.max_seq_len:
            # Keep trailing max_seq_len tokens (preserves supervised tail!)
            toks = toks[-args.max_seq_len :]
            mask = mask[-args.max_seq_len :]
        # Require at least 16 supervised tokens in trailing 2560 window
        tail_sup = sum(mask[max(0, len(mask) - 2560) :])
        if len(toks) < 32 or tail_sup < 16:
            continue
        final_records.append((sid, dom, split, toks, mask))
        dom_counts[dom] += 1
        split_counts[split] += 1
        total_toks += len(toks)
        total_sup += tail_sup
        if len(toks) >= 4096:
            long_ctx_count += 1

    # Shuffle final records deterministically
    rng.shuffle(final_records)

    with open(args.out_manifest, "wb") as f:
        f.write(struct.pack("<I", len(final_records)))
        for sid, dom, split, toks, mask in final_records:
            f.write(struct.pack("<4I", sid, dom, split, len(toks)))
            f.write(struct.pack(f"<{len(toks)}i", *toks))
            f.write(bytes(mask))

    print(f"Wrote {args.out_manifest}: {len(final_records)} samples")
    print(f"  total_prefill_tokens = {total_toks:,} | trailing_sup_tokens = {total_sup:,} | long_ctx(>=4K) = {long_ctx_count}")
    print(f"  domains (0=code,1=tool,2=reason,3=ptbr) = {dict(sorted(dom_counts.items()))}")
    print(f"  splits  (0=train,1=val)                 = {dict(sorted(split_counts.items()))}")


if __name__ == "__main__":
    main()
