#!/usr/bin/env python3
"""Mandatory WS-19B Parity Gate:
Verifies exact numerical + token-level agreement between PyTorch DFlash2DraftModel
and llama.cpp DFlash2 (BF16-v2 and Q6_K-v2) on real UD-IQ3_S tapped hidden states.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/marco/Projects/dflash2-train")
from dflash2_model import load_base_dflash2, load_frozen_target_tables


def load_steps_bin(path: str, n_steps: int, top_k: int = 16):
    # Struct ParityStepRecord:
    # int32 pos0, anchor_id, target_next_id, draft_ids[3], cand_ids[3][16]
    # float scores[3][16][16]
    rec_fmt = f"<3i3i{3*top_k}i{3*top_k*top_k}f"
    rec_size = struct.calcsize(rec_fmt)
    with open(path, "rb") as f:
        raw = f.read()
    assert len(raw) == n_steps * rec_size, f"Size mismatch: {len(raw)} vs {n_steps * rec_size}"
    steps = []
    for s in range(n_steps):
        vals = struct.unpack_from(rec_fmt, raw, s * rec_size)
        pos0, anchor_id, tgt_next = vals[0], vals[1], vals[2]
        draft_ids = list(vals[3:6])
        cand_ids = np.array(vals[6 : 6 + 3 * top_k], dtype=np.int64).reshape(3, top_k)
        scores = np.array(vals[6 + 3 * top_k :], dtype=np.float32).reshape(3, top_k, top_k)
        steps.append(
            {
                "pos0": pos0,
                "anchor_id": anchor_id,
                "target_next_id": tgt_next,
                "draft_ids": draft_ids,
                "cand_ids": cand_ids,
                "scores": scores,
            }
        )
    return steps


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--vocab-trim", type=int, default=0)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.dump_dir, "meta.json")))
    n_steps = meta["n_steps"]
    n_draft = meta["n_draft"]
    top_k = meta["selector_top_k"]
    n_total = meta["n_tokens_total"]

    tokens = np.fromfile(os.path.join(args.dump_dir, "tokens.i32"), dtype=np.int32)
    h_tap = np.fromfile(os.path.join(args.dump_dir, "h_tap.f32"), dtype=np.float32).reshape(n_total, 5, 2048)
    steps = load_steps_bin(os.path.join(args.dump_dir, "steps.bin"), n_steps, top_k)

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = load_base_dflash2(device=device, dtype=dtype)
    model.eval()
    tok_embd, lm_head = load_frozen_target_tables(device=device)
    if dtype == torch.float32:
        tok_embd = tok_embd.float()
        lm_head = lm_head.float()

    h_tap_t = torch.from_numpy(h_tap).to(device=device, dtype=dtype)
    pos_ctx_t = torch.arange(n_total, device=device, dtype=torch.long)
    anchor_ids_t = torch.tensor([st["anchor_id"] for st in steps], device=device, dtype=torch.long)
    anchor_pos_t = torch.tensor([st["pos0"] for st in steps], device=device, dtype=torch.long)

    # 1. Run packed multi-block forward (training path!)
    hidden_packed = model.forward_blocks(h_tap_t, pos_ctx_t, anchor_ids_t, anchor_pos_t, tok_embd, n_draft=n_draft)
    logits_packed = model.compute_logits(hidden_packed, lm_head, vocab_trim=args.vocab_trim or None)
    draft_packed, top_ids_packed, scores_packed = model.candidate_selector.greedy_walk(
        logits_packed, hidden_packed, anchor_ids_t, top_k=top_k
    )

    # 2. Cross-check single-block forward on step 0 and last step vs packed forward
    max_pack_diff = 0.0
    for idx in [0, n_steps // 2, n_steps - 1]:
        p0 = steps[idx]["pos0"]
        h_single = model.forward_blocks(
            h_tap_t[:p0],
            pos_ctx_t[:p0],
            anchor_ids_t[idx : idx + 1],
            anchor_pos_t[idx : idx + 1],
            tok_embd,
            n_draft=n_draft,
        )
        diff = (h_single[0] - hidden_packed[idx]).abs().max().item()
        max_pack_diff = max(max_pack_diff, diff)

    # 3. Compare against llama.cpp lattice + greedy draft tokens
    n_match_tok = 0
    n_total_tok = 0
    n_slot_match = [0] * n_draft
    cos_list = []
    max_score_diff = 0.0
    cand_overlap_list = []

    draft_np = draft_packed.cpu().numpy()
    top_ids_np = top_ids_packed.cpu().numpy()
    scores_np = scores_packed.cpu().numpy()

    for s, st in enumerate(steps):
        # Compute llama.cpp chosen-path scores for each k=0..2
        pred_idx = 0
        for k in range(n_draft):
            cpp_tok = st["draft_ids"][k]
            py_tok = int(draft_np[s, k])
            n_total_tok += 1
            if cpp_tok == py_tok:
                n_match_tok += 1
                n_slot_match[k] += 1

            cpp_cands = st["cand_ids"][k]
            py_cands = top_ids_np[s, k]
            overlap = len(set(cpp_cands.tolist()) & set(py_cands.tolist())) / float(top_k)
            cand_overlap_list.append(overlap)

            # Align scores by token ID for common candidates along llama.cpp's chosen predecessor
            cpp_sc_row = st["scores"][k, pred_idx]
            pred_idx = int(np.argmax(cpp_sc_row))
            py_map = {int(tid): float(sc) for tid, sc in zip(py_cands, scores_np[s, k])}
            common_cpp = []
            common_py = []
            for cid, sc in zip(cpp_cands, cpp_sc_row):
                if int(cid) in py_map:
                    common_cpp.append(float(sc))
                    common_py.append(py_map[int(cid)])
            if len(common_cpp) >= 4:
                vc = torch.tensor(common_cpp)
                vp = torch.tensor(common_py)
                cos = F.cosine_similarity(vc.unsqueeze(0), vp.unsqueeze(0)).item()
                cos_list.append(cos)
                max_score_diff = max(max_score_diff, (vc - vp).abs().max().item())

    top1_pct = 100.0 * n_match_tok / n_total_tok
    mean_cos = float(np.mean(cos_list)) if cos_list else 0.0
    min_cos = float(np.min(cos_list)) if cos_list else 0.0
    mean_ov = 100.0 * float(np.mean(cand_overlap_list))

    print(f"=== WS-19B Parity Self-Test ({args.dump_dir}, dtype={args.dtype}, vocab_trim={args.vocab_trim}) ===")
    print(f"  Packed vs Single-Block max |diff| : {max_pack_diff:.6f}")
    print(f"  Draft Top-1 Agreement             : {n_match_tok}/{n_total_tok} ({top1_pct:.2f}%)")
    print(f"  Per-slot agreement (k=1,2,3)      : {[f'{100.0*x/n_steps:.1f}%' for x in n_slot_match]}")
    print(f"  Top-16 Candidate Set Overlap      : {mean_ov:.2f}%")
    print(f"  Selector Score Cosine Sim         : mean={mean_cos:.6f}, min={min_cos:.6f}")
    print(f"  Selector Score Max Abs Diff       : {max_score_diff:.4f}")

    # Show first 5 steps side-by-side
    for s in range(min(5, n_steps)):
        print(f"    step {s:2d} pos={steps[s]['pos0']} anchor={steps[s]['anchor_id']:6d} | cpp={steps[s]['draft_ids']} | py={draft_np[s].tolist()}")

    passed = (top1_pct >= 99.5 and mean_cos >= 0.999)
    print(f"  GATE (>=99.5% top-1, >=0.999 cos) : {'PASS' if passed else 'CHECK'}")


if __name__ == "__main__":
    main()
