#!/usr/bin/env python3
"""WS-20E: Wave 20 Track 2 — 5-Slot (K_max=5) Acceptance-Aware Draft-OPD Post-Training of Qwen4-35B-A3B-DFlash2 (v4).

Upgrades over Wave 19 v3:
  1. Full 5-slot supervision (n_draft=5, matching Track 1 WS-20B/C unlocked K in {2..5}).
  2. Online acceptance-aware Draft-OPD asymmetric KL loss:
     - Runs student greedy_walk online per batch to identify exact accepted prefix vs first-rejected bottleneck.
     - Accepted positions: Forward KL + CE (preserves confidence calibration for WS-20C Adaptive-K).
     - First rejected position: Boosted (1.8x) Forward KL + Reverse KL over (target_top16 U draft_top16)
       to actively suppress high-confidence wrong draft tokens that truncate acceptance streaks.
  3. Validation evaluates BOTH AL@3 and AL@5 using WS-20D frequency-remapped VocabTrim=98304 LUT.
  4. Zero AdamW weight decay (wd=0.0), sparse-safe exact L2-SP anchor regularization toward pretrained base,
     and post-training WiSE-FT interpolation sweep (alpha in {0.50, 0.65, 0.80, 0.90, 1.00}).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, "/home/marco/Projects/dflash2-train")
from dflash2_model import load_base_dflash2, load_frozen_target_tables

MAGIC = 0xDF190001
N_TAPS = 5
N_EMBD = 2048
N_DRAFT = 5
DOM_NAMES = {0: "coding", 1: "tool_call", 2: "reasoning", 3: "pt_br"}
DEFAULT_LUT = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/vocab_remap_98304.bin"


def quick_onpol_ratio(data_dir: str, entry: dict[str, Any]) -> float:
    path = os.path.join(data_dir, entry["shard"])
    with open(path, "rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["bytes"])
    _, _, _, _, _, win_len, n_sup, top_k = struct.unpack_from("<8I", raw, 0)
    off = 32
    toks = np.frombuffer(raw, dtype=np.int32, count=win_len, offset=off)
    off += win_len * 4 + win_len + win_len * N_TAPS * N_EMBD * 2
    sup_pos = np.frombuffer(raw, dtype=np.uint32, count=n_sup, offset=off)
    off += n_sup * 4
    tids = np.frombuffer(raw, dtype=np.int32, count=n_sup * top_k, offset=off).reshape(n_sup, top_k)
    return float((tids[:, 0] == toks[sup_pos]).mean()) if n_sup > 0 else 0.0


def read_window_record(entry: dict[str, Any]) -> dict[str, Any]:
    path = os.path.join(entry["_data_dir"], entry["shard"])
    with open(path, "rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["bytes"])

    off = 0
    magic, sample_id, domain_id, split_id, pos_start, win_len, n_sup, top_k = struct.unpack_from("<8I", raw, off)
    assert magic == MAGIC
    off += 32

    tokens = np.frombuffer(raw, dtype=np.int32, count=win_len, offset=off).copy()
    off += win_len * 4
    loss_mask = np.frombuffer(raw, dtype=np.uint8, count=win_len, offset=off).copy()
    off += win_len
    h_tap_f16 = np.frombuffer(raw, dtype=np.float16, count=win_len * N_TAPS * N_EMBD, offset=off).reshape(
        win_len, N_TAPS, N_EMBD
    ).copy()
    off += win_len * N_TAPS * N_EMBD * 2
    sup_pos = np.frombuffer(raw, dtype=np.uint32, count=n_sup, offset=off).copy()
    off += n_sup * 4
    teacher_ids = np.frombuffer(raw, dtype=np.int32, count=n_sup * top_k, offset=off).reshape(n_sup, top_k).copy()
    off += n_sup * top_k * 4
    teacher_logits = np.frombuffer(raw, dtype=np.float16, count=n_sup * top_k, offset=off).reshape(n_sup, top_k).copy()
    off += n_sup * top_k * 2

    pos_to_sup = np.full(win_len, -1, dtype=np.int32)
    pos_to_sup[sup_pos] = np.arange(n_sup, dtype=np.int32)
    valid_anchors = [
        a for a in range(1, win_len - N_DRAFT)
        if all(pos_to_sup[a + k] >= 0 for k in range(1, N_DRAFT + 1))
    ]

    return {
        "sample_id": sample_id,
        "domain": domain_id,
        "split": split_id,
        "pos_start": pos_start,
        "win_len": win_len,
        "tokens": tokens,
        "h_tap": h_tap_f16,
        "pos_to_sup": pos_to_sup,
        "teacher_ids": teacher_ids,
        "teacher_logits": teacher_logits,
        "valid_anchors": np.array(valid_anchors, dtype=np.int32),
        "seq_len": entry.get("seq_len", pos_start + win_len),
        "onpol": entry.get("_onpol", 1.0),
    }


def sample_anchors(rec: dict[str, Any], max_blocks: int, rng: random.Random, deterministic: bool = False) -> np.ndarray:
    va = rec["valid_anchors"]
    if len(va) <= max_blocks:
        return va
    if deterministic:
        return va[np.linspace(0, len(va) - 1, max_blocks, dtype=np.int64)]
    stride = len(va) / float(max_blocks)
    phase = rng.uniform(0.0, stride)
    idxs = np.unique(np.clip((phase + np.arange(max_blocks) * stride).astype(np.int64), 0, len(va) - 1))
    return va[idxs]


def prepare_window_tensors(rec: dict[str, Any], anchors: np.ndarray, device: torch.device):
    pos_start = rec["pos_start"]
    win_len = rec["win_len"]
    h_tap = torch.from_numpy(rec["h_tap"]).to(device=device, dtype=torch.bfloat16, non_blocking=True)
    pos_ctx = torch.arange(pos_start, pos_start + win_len, device=device, dtype=torch.long)
    anchor_ids = torch.from_numpy(rec["tokens"][anchors]).to(device=device, dtype=torch.long)
    anchor_pos = torch.from_numpy(anchors + pos_start).to(device=device, dtype=torch.long)

    p2s = rec["pos_to_sup"]
    sup_idx = np.stack([p2s[anchors + k] for k in range(1, N_DRAFT + 1)], axis=1)
    t_ids_np = rec["teacher_ids"][sup_idx]  # [M, 5, 16]

    masks = [np.ones(len(anchors), dtype=np.float32)]
    for k in range(1, N_DRAFT):
        tok_prev = rec["tokens"][anchors + k]
        mk = masks[-1] * (tok_prev == t_ids_np[:, k - 1, 0]).astype(np.float32)
        masks.append(mk)
    chain_mask = torch.from_numpy(np.stack(masks, axis=1)).to(device=device)  # [M, 5]

    t_ids = torch.from_numpy(t_ids_np).to(device=device, dtype=torch.long)
    t_logits = torch.from_numpy(rec["teacher_logits"][sup_idx]).to(device=device, dtype=torch.float32)
    return h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, t_logits, chain_mask


@torch.no_grad()
def greedy_walk_remapped(
    model,
    hidden_pred: torch.Tensor,
    lm_head_sub: torch.Tensor,
    vocab_lut: torch.Tensor,
    anchor_ids: torch.Tensor,
    top_k: int = 16,
) -> torch.Tensor:
    """Exact match to WS-20D remapped VocabTrim=98304 + DFlash2 selector walk."""
    logits_sub = F.linear(hidden_pred, lm_head_sub.to(hidden_pred.dtype))
    if model.cfg.output_multiplier != 1.0:
        logits_sub = logits_sub * model.cfg.output_multiplier
    M, K, _ = logits_sub.shape
    top_vals, top_sub_idx = torch.topk(logits_sub.float(), k=top_k, dim=-1)  # [M, K, 16]
    top_ids = vocab_lut[top_sub_idx]  # true target vocab IDs!
    gates = model.candidate_selector.gate(hidden_pred)  # [M, K, R]

    draft_tokens = torch.empty((M, K), dtype=torch.long, device=logits_sub.device)
    prev_ids = anchor_ids.long()
    for k in range(K):
        sc = model.candidate_selector.score_candidates(gates[:, k, :], prev_ids, top_ids[:, k, :], top_vals[:, k, :])
        best_idx = torch.argmax(sc, dim=-1)
        prev_ids = top_ids[torch.arange(M, device=top_ids.device), k, best_idx]
        draft_tokens[:, k] = prev_ids
    return draft_tokens


@torch.no_grad()
def evaluate_al5(
    model,
    val_entries: list[dict[str, Any]],
    token_embd: torch.Tensor,
    lm_head_sub: torch.Tensor,
    vocab_lut: torch.Tensor,
    device: torch.device,
    max_blocks_per_win: int = 64,
) -> dict[str, Any]:
    model.eval()
    # [n_b, c1, c12, c123, c1234, c12345]
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    rng = random.Random(0)

    for entry in val_entries:
        rec = read_window_record(entry)
        if len(rec["valid_anchors"]) == 0:
            continue
        anchors = sample_anchors(rec, max_blocks_per_win, rng, deterministic=True)
        h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, _, chain_mask = prepare_window_tensors(rec, anchors, device)

        onpol = chain_mask[:, N_DRAFT - 1] > 0.5
        if int(onpol.sum().item()) >= 4:
            anchor_ids = anchor_ids[onpol]
            anchor_pos = anchor_pos[onpol]
            t_ids = t_ids[onpol]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden_pred = model.forward_blocks(h_tap, pos_ctx, anchor_ids, anchor_pos, token_embd, n_draft=N_DRAFT)
            draft_toks = greedy_walk_remapped(model, hidden_pred, lm_head_sub, vocab_lut, anchor_ids, top_k=16)

        tgt_greedy = t_ids[:, :, 0]
        eq = draft_toks == tgt_greedy
        pref = torch.cumprod(eq.int(), dim=1)  # [M, 5]

        n_b = int(anchor_ids.shape[0])
        cs = [int(pref[:, k].sum().item()) for k in range(N_DRAFT)]
        dom_name = DOM_NAMES.get(rec["domain"], f"dom{rec['domain']}")
        buckets = [dom_name, "all", "long_ctx" if rec["seq_len"] >= 4096 else "short_ctx"]
        if rec["onpol"] >= 0.90:
            buckets.append("onpolicy_only")
        for b in buckets:
            s = stats[b]
            s[0] += n_b
            for k in range(N_DRAFT):
                s[k + 1] += cs[k]

    out: dict[str, Any] = {}
    for k, vals in sorted(stats.items()):
        n_b = vals[0]
        if n_b == 0:
            continue
        accs = [vals[j + 1] / n_b for j in range(N_DRAFT)]
        out[k] = {
            "n_blocks": n_b,
            "al3": round(1.0 + sum(accs[:3]), 4),
            "al5": round(1.0 + sum(accs[:5]), 4),
            "a1": round(accs[0], 4),
            "a3": round(accs[2], 4),
            "a5": round(accs[4], 4),
        }
    model.train()
    return out


def compute_draft_opd_loss(
    model,
    h_tap: torch.Tensor,
    pos_ctx: torch.Tensor,
    anchor_ids: torch.Tensor,
    anchor_pos: torch.Tensor,
    t_ids: torch.Tensor,
    t_logits: torch.Tensor,
    chain_mask: torch.Tensor,
    token_embd: torch.Tensor,
    lm_head: torch.Tensor,
    slot_weights: torch.Tensor,
    lambda_ce: float = 0.40,
    lambda_sel: float = 0.50,
    beta_rkl: float = 0.25,
    rej_boost: float = 1.8,
) -> tuple[torch.Tensor, float, float, float]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden_pred = model.forward_blocks(h_tap, pos_ctx, anchor_ids, anchor_pos, token_embd, n_draft=N_DRAFT)
        logits_full = model.compute_logits(hidden_pred, lm_head, vocab_trim=None)

    logits_f32 = logits_full.float()
    log_p_dft = F.log_softmax(logits_f32, dim=-1)
    log_p_top = log_p_dft.gather(-1, t_ids)  # [M, 5, 16]

    p_tgt = F.softmax(t_logits, dim=-1)
    log_p_tgt = torch.log(p_tgt.clamp_min(1e-12))

    # Online student greedy walk for Draft-OPD acceptance-aware weighting
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        draft_toks, dft_top16, _ = model.candidate_selector.greedy_walk(
            logits_f32.detach(), hidden_pred.detach(), anchor_ids, top_k=16
        )
        tgt_greedy = t_ids[:, :, 0]  # [M, 5]
        eq = (draft_toks == tgt_greedy).float()
        acc_prefix = torch.cumprod(eq, dim=1)
        prev_acc = torch.cat((torch.ones_like(eq[:, :1]), acc_prefix[:, :-1]), dim=1)
        first_rej = prev_acc * (1.0 - eq)   # [M, 5]: exact first rejected position!
        after_rej = 1.0 - prev_acc

        dup_mask = (dft_top16.unsqueeze(-1) == t_ids.unsqueeze(-2)).any(dim=-1)
        cand_32 = torch.cat((t_ids, dft_top16), dim=-1)  # [M, 5, 32]
        prev_true = torch.cat((anchor_ids.unsqueeze(1), t_ids[:, :-1, 0]), dim=1)  # [M, 5]

    # Forward KL + CE on unary logits
    kl_unary_fwd = (p_tgt * (log_p_tgt - log_p_top)).sum(dim=-1)  # [M, 5]
    ce_unary = -log_p_top[..., 0]
    loss_unary_fwd = (1.0 - lambda_ce) * kl_unary_fwd + lambda_ce * ce_unary

    # Reverse KL on candidate union (penalizes student mass on wrong draft tokens at rejection!)
    u_cand_logits = logits_f32.gather(-1, cand_32)
    u_cand_masked = u_cand_logits.clone()
    u_cand_masked[..., 16:] = u_cand_masked[..., 16:].masked_fill(dup_mask, -1e4)
    log_q_u = F.log_softmax(u_cand_masked, dim=-1)
    q_u = torch.exp(log_q_u)
    # Target log-prob over union: true log_p_tgt on [:16], smooth tail floor on non-target draft tokens
    tail_floor = (log_p_tgt.min(dim=-1, keepdim=True).values - 3.0).clamp(min=-14.0, max=-6.0)
    log_p_tgt_u = torch.cat((log_p_tgt, tail_floor.expand_as(log_q_u[..., 16:])), dim=-1)
    rkl_unary = (q_u * (log_q_u - log_p_tgt_u)).sum(dim=-1).clamp_min(0.0)  # [M, 5]

    # Candidate selector loss (Forward KL + CE + Reverse KL)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gates = model.candidate_selector.gate(hidden_pred)
        scores_32 = model.candidate_selector.score_candidates(gates, prev_true, cand_32, u_cand_logits)

    scores_masked = scores_32.clone()
    scores_masked[..., 16:] = scores_masked[..., 16:].masked_fill(dup_mask, -1e4)
    log_p_sel = F.log_softmax(scores_masked, dim=-1)
    p_sel = torch.exp(log_p_sel)
    kl_sel_fwd = (p_tgt * (log_p_tgt - log_p_sel[..., :16])).sum(dim=-1)
    ce_sel = -log_p_sel[..., 0]
    loss_sel_fwd = (1.0 - lambda_ce) * kl_sel_fwd + lambda_ce * ce_sel
    rkl_sel = (p_sel * (log_p_sel - log_p_tgt_u)).sum(dim=-1).clamp_min(0.0)

    # Acceptance-aware Draft-OPD combination:
    # - Accepted prefix: pure Forward KL + CE (weight 1.0)
    # - First rejected bottleneck: boosted (rej_boost) Forward + beta_rkl * Reverse KL
    # - After rejection: mild 0.55 * Forward KL (multi-step conditioning)
    opd_w = acc_prefix * 1.0 + first_rej * rej_boost + after_rej * 0.55
    pos_rkl = first_rej * (rkl_unary + lambda_sel * rkl_sel)
    pos_fwd = loss_unary_fwd + lambda_sel * loss_sel_fwd
    total_pos = opd_w * pos_fwd + (rej_boost * beta_rkl) * pos_rkl

    eff_w = slot_weights.view(1, N_DRAFT) * chain_mask
    denom = eff_w.sum().clamp_min(1e-6)
    loss = (total_pos * eff_w).sum() / denom
    return (
        loss,
        float((loss_unary_fwd * eff_w).sum().item() / denom.item()),
        float((loss_sel_fwd * eff_w).sum().item() / denom.item()),
        float((rkl_unary * first_rej * eff_w).sum().item() / (first_rej * eff_w).sum().clamp_min(1e-6).item()),
    )


def save_bf16_safetensors(sd_like: dict[str, torch.Tensor], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in sd_like.items()}
    save_file(sd, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocab-lut", default=DEFAULT_LUT)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--l2sp-beta", type=float, default=5e-5)
    ap.add_argument("--lambda-ce", type=float, default=0.40)
    ap.add_argument("--lambda-sel", type=float, default=0.50)
    ap.add_argument("--beta-rkl", type=float, default=0.25)
    ap.add_argument("--rej-boost", type=float, default=1.8)
    ap.add_argument("--max-blocks", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every-frac", type=float, default=0.25)
    ap.add_argument("--min-onpol-match", type=float, default=0.72)
    ap.add_argument("--onpol-weight", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    all_entries = []
    for ddir in args.data_dirs:
        idx_path = os.path.join(ddir, "index.jsonl")
        for ln in open(idx_path):
            if not ln.strip():
                continue
            e = json.loads(ln)
            e["_data_dir"] = ddir
            e["_onpol"] = quick_onpol_ratio(ddir, e)
            all_entries.append(e)

    train_base = [e for e in all_entries if e["split"] == 0 and e["_onpol"] >= args.min_onpol_match]
    val_entries = [e for e in all_entries if e["split"] == 1 and e["_onpol"] >= 0.70]

    train_epoch_pool = []
    for e in train_base:
        rep = args.onpol_weight if e["_onpol"] >= 0.90 else 1
        train_epoch_pool.extend([e] * rep)

    print(
        f"Loaded {len(all_entries)} total -> {len(train_base)} filtered train ({len(train_epoch_pool)} weighted/epoch) + {len(val_entries)} val",
        flush=True,
    )

    device = torch.device("cuda")
    model = load_base_dflash2(device=device, dtype=torch.float32)
    token_embd, lm_head = load_frozen_target_tables(device=device)

    lut_np = np.fromfile(args.vocab_lut, dtype=np.int32)
    vocab_lut = torch.from_numpy(lut_np).to(device=device, dtype=torch.long)
    lm_head_sub = lm_head[vocab_lut].contiguous()
    print(f"Loaded WS-20D vocab LUT ({len(lut_np)} IDs) for AL@3/AL@5 validation", flush=True)

    anchor_params = {
        name: p.detach().to(device=device, dtype=torch.bfloat16).clone()
        for name, p in model.named_parameters()
    }

    slot_w = torch.tensor([1.0, 0.80, 0.65, 0.50, 0.40], device=device, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()

    print("\n--- Step 0 Baseline Val AL@3 / AL@5 (WS-20D remapped VocabTrim=98304) ---", flush=True)
    base_val = evaluate_al5(model, val_entries, token_embd, lm_head_sub, vocab_lut, device)
    print(json.dumps(base_val, indent=2), flush=True)
    base_reason = base_val.get("reasoning", {}).get("al5", 0.0)
    base_ptbr = base_val.get("pt_br", {}).get("al5", 0.0)

    def score_val(v: dict[str, Any]) -> float:
        return (
            0.35 * v.get("coding", {}).get("al5", 0.0)
            + 0.25 * v.get("tool_call", {}).get("al5", 0.0)
            + 0.20 * v.get("reasoning", {}).get("al5", 0.0)
            + 0.10 * v.get("pt_br", {}).get("al5", 0.0)
            + 0.10 * v.get("long_ctx", {}).get("al5", 0.0)
        )

    best_score = score_val(base_val)
    best_val = base_val
    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"step": 0, "epoch": 0.0, "val": base_val, "score": best_score}]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    total_windows = int(round(len(train_epoch_pool) * args.epochs))
    total_opt_steps = max(1, total_windows // args.grad_accum)
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_frac)))
    eval_every_steps = max(1, int(round((len(train_epoch_pool) * args.eval_every_frac) / args.grad_accum)))
    print(
        f"\nDraft-OPD v4 plan: {args.epochs} epochs = {total_windows} windows -> {total_opt_steps} opt steps "
        f"(n_draft={N_DRAFT}, grad_accum={args.grad_accum}, lr={args.lr:.1e}->{args.min_lr:.1e}, "
        f"l2sp={args.l2sp_beta:.1e}, beta_rkl={args.beta_rkl}, rej_boost={args.rej_boost}, wd=0.0)",
        flush=True,
    )

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = min(max(float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)), 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    rng = random.Random(args.seed)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    win_seen = 0
    accum_cnt = 0
    accum_loss = accum_u = accum_s = accum_r = 0.0
    t_start = time.time()

    while win_seen < total_windows:
        epoch_list = list(train_epoch_pool)
        rng.shuffle(epoch_list)
        for entry in epoch_list:
            if win_seen >= total_windows:
                break
            rec = read_window_record(entry)
            if len(rec["valid_anchors"]) == 0:
                continue
            anchors = sample_anchors(rec, args.max_blocks, rng, deterministic=False)
            h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, t_logits, chain_mask = prepare_window_tensors(
                rec, anchors, device
            )
            loss, lu, ls, lrkl = compute_draft_opd_loss(
                model, h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, t_logits, chain_mask,
                token_embd, lm_head, slot_w,
                lambda_ce=args.lambda_ce, lambda_sel=args.lambda_sel,
                beta_rkl=args.beta_rkl, rej_boost=args.rej_boost,
            )
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item())
            accum_u += lu
            accum_s += ls
            accum_r += lrkl
            accum_cnt += 1
            win_seen += 1

            if accum_cnt == args.grad_accum or win_seen == total_windows:
                if args.l2sp_beta > 0.0:
                    for name, p in model.named_parameters():
                        if p.grad is None:
                            continue
                        if "codebook" in name:
                            active = p.grad.abs().sum(dim=-1) > 0
                            if active.any():
                                p.grad[active].add_(p.data[active] - anchor_params[name][active].float(), alpha=args.l2sp_beta)
                        else:
                            p.grad.add_(p.data - anchor_params[name].float(), alpha=args.l2sp_beta)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                cur_lr = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 20 == 0 or opt_step == total_opt_steps:
                    dt = time.time() - t_start
                    ep_f = win_seen / float(len(train_epoch_pool))
                    print(
                        f"step {opt_step:4d}/{total_opt_steps} (ep {ep_f:.2f}) | "
                        f"loss={accum_loss/accum_cnt:.4f} (u={accum_u/accum_cnt:.4f}, sel={accum_s/accum_cnt:.4f}, rkl={accum_r/accum_cnt:.4f}) | "
                        f"gnorm={grad_norm:.2f} | lr={cur_lr:.2e} | {dt:.0f}s",
                        flush=True,
                    )

                accum_cnt = 0
                accum_loss = accum_u = accum_s = accum_r = 0.0

                if opt_step % eval_every_steps == 0 or opt_step == total_opt_steps:
                    ep_f = win_seen / float(len(train_epoch_pool))
                    val = evaluate_al5(model, val_entries, token_embd, lm_head_sub, vocab_lut, device)
                    sc = score_val(val)
                    r_al = val.get("reasoning", {}).get("al5", 0.0)
                    p_al = val.get("pt_br", {}).get("al5", 0.0)
                    c_al = val.get("coding", {}).get("al5", 0.0)
                    t_al = val.get("tool_call", {}).get("al5", 0.0)
                    l_al = val.get("long_ctx", {}).get("al5", 0.0)
                    no_regress = (r_al >= base_reason - 0.05) and (p_al >= base_ptbr - 0.05)
                    tag = ""
                    if sc > best_score and no_regress:
                        best_score = sc
                        best_val = val
                        best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        save_bf16_safetensors(best_sd_cpu, os.path.join(args.out_dir, "best.safetensors"))
                        tag = " *NEW BEST*"
                    print(
                        f"\n[EVAL step {opt_step} ep {ep_f:.2f}] score5={sc:.4f} | "
                        f"code={c_al:.3f} tool={t_al:.3f} reason={r_al:.3f} ptbr={p_al:.3f} long={l_al:.3f} "
                        f"al3={val.get('all',{}).get('al3',0):.3f} al5={val.get('all',{}).get('al5',0):.3f}{tag}\n",
                        flush=True,
                    )
                    history.append({"step": opt_step, "epoch": round(ep_f, 3), "val": val, "score": sc})
                    json.dump(history, open(os.path.join(args.out_dir, "history.json"), "w"), indent=2)

    save_bf16_safetensors(model.state_dict(), os.path.join(args.out_dir, "last.safetensors"))

    print("\n=== WiSE-FT Anchor Interpolation Sweep (alpha * best + (1-alpha) * base) ===", flush=True)
    wise_results = {}
    best_wise_alpha = 1.0
    best_wise_score = -1.0
    for alpha in [0.50, 0.65, 0.80, 0.90, 1.00]:
        interp_sd = {}
        for name, p_best in best_sd_cpu.items():
            p0 = anchor_params[name].float().cpu()
            interp_sd[name] = alpha * p_best + (1.0 - alpha) * p0
        model.load_state_dict({k: v.to(device) for k, v in interp_sd.items()}, strict=True)
        val = evaluate_al5(model, val_entries, token_embd, lm_head_sub, vocab_lut, device)
        sc = score_val(val)
        wise_results[f"a{int(alpha*100):03d}"] = {"alpha": alpha, "score": round(sc, 4), "val": val}
        print(
            f"  alpha={alpha:.2f} | score5={sc:.4f} | code={val.get('coding',{}).get('al5',0):.3f} "
            f"tool={val.get('tool_call',{}).get('al5',0):.3f} reason={val.get('reasoning',{}).get('al5',0):.3f} "
            f"ptbr={val.get('pt_br',{}).get('al5',0):.3f} long={val.get('long_ctx',{}).get('al5',0):.3f} "
            f"all_al3={val.get('all',{}).get('al3',0):.3f} all_al5={val.get('all',{}).get('al5',0):.3f}",
            flush=True,
        )
        if sc > best_wise_score:
            best_wise_score = sc
            best_wise_alpha = alpha
            save_bf16_safetensors(interp_sd, os.path.join(args.out_dir, "best_wise.safetensors"))
        if alpha in (0.65, 0.80, 0.90):
            save_bf16_safetensors(interp_sd, os.path.join(args.out_dir, f"best_a{int(alpha*100):03d}.safetensors"))
    wise_results["best_wise_alpha"] = best_wise_alpha
    json.dump(wise_results, open(os.path.join(args.out_dir, "wise_ft.json"), "w"), indent=2)
    print(f"\nDone! Best WiSE-FT alpha={best_wise_alpha:.2f} (score5={best_wise_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
