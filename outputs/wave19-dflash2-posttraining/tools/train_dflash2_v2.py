#!/usr/bin/env python3
"""WS-19C Run 2: Improved On-Policy Post-Training of Qwen4-35B-A3B-DFlash2.

Key upgrades over Run 1:
  1. ZERO AdamW weight_decay toward 0 (fixes pretrained codebook & backbone erosion!).
  2. Sparse-safe exact L2-SP anchor regularization toward base model.safetensors:
     - Dense weights anchored to theta_0 with l2sp_beta.
     - 248K-row selector codebooks ONLY anchored on rows with non-zero gradient so every
       untouched vocabulary token stays 100.0% bit-identical to pretrained DFlash2!
  3. Multi-directory corpus loader combining v1 + v2 pure on-policy rollouts (weighted 3x)
     and high-agreement real coding-agent trajectories (filtered by on-policy match >= 0.72).
  4. Sharper greedy-aligned distillation (lambda_ce=0.45, slot_w=[1.0, 0.75, 0.55]) and
     stronger optimization budget (lr=4e-5 -> 2e-6, grad_accum=8, ~600+ opt steps).
  5. Post-training WiSE-FT anchor interpolation sweep (alpha in {0.5, 0.65, 0.8, 0.9, 1.0}).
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
DOM_NAMES = {0: "coding", 1: "tool_call", 2: "reasoning", 3: "pt_br"}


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
        a for a in range(1, win_len - 3)
        if pos_to_sup[a + 1] >= 0 and pos_to_sup[a + 2] >= 0 and pos_to_sup[a + 3] >= 0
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
    sup_idx = np.stack([p2s[anchors + 1], p2s[anchors + 2], p2s[anchors + 3]], axis=1)
    t_ids_np = rec["teacher_ids"][sup_idx]

    tok_next1 = rec["tokens"][anchors + 1]
    tok_next2 = rec["tokens"][anchors + 2]
    m0 = np.ones(len(anchors), dtype=np.float32)
    m1 = (tok_next1 == t_ids_np[:, 0, 0]).astype(np.float32)
    m2 = m1 * (tok_next2 == t_ids_np[:, 1, 0]).astype(np.float32)
    chain_mask = torch.from_numpy(np.stack([m0, m1, m2], axis=1)).to(device=device)

    t_ids = torch.from_numpy(t_ids_np).to(device=device, dtype=torch.long)
    t_logits = torch.from_numpy(rec["teacher_logits"][sup_idx]).to(device=device, dtype=torch.float32)
    return h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, t_logits, chain_mask


@torch.no_grad()
def evaluate_al(
    model,
    val_entries: list[dict[str, Any]],
    token_embd: torch.Tensor,
    lm_head: torch.Tensor,
    device: torch.device,
    vocab_trim: int = 98304,
    max_blocks_per_win: int = 80,
) -> dict[str, Any]:
    model.eval()
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    rng = random.Random(0)

    for entry in val_entries:
        rec = read_window_record(entry)
        if len(rec["valid_anchors"]) == 0:
            continue
        anchors = sample_anchors(rec, max_blocks_per_win, rng, deterministic=True)
        h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, _, chain_mask = prepare_window_tensors(rec, anchors, device)

        onpol = chain_mask[:, 2] > 0.5
        if int(onpol.sum().item()) >= 4:
            anchor_ids = anchor_ids[onpol]
            anchor_pos = anchor_pos[onpol]
            t_ids = t_ids[onpol]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden_pred = model.forward_blocks(h_tap, pos_ctx, anchor_ids, anchor_pos, token_embd, n_draft=3)
            logits = model.compute_logits(hidden_pred, lm_head, vocab_trim=vocab_trim)
            draft_toks, _, _ = model.candidate_selector.greedy_walk(logits, hidden_pred, anchor_ids, top_k=16)

        tgt_greedy = t_ids[:, :, 0]
        eq = draft_toks == tgt_greedy
        m1 = eq[:, 0]
        m12 = m1 & eq[:, 1]
        m123 = m12 & eq[:, 2]

        n_b = int(anchor_ids.shape[0])
        c1, c12, c123 = int(m1.sum().item()), int(m12.sum().item()), int(m123.sum().item())
        dom_name = DOM_NAMES.get(rec["domain"], f"dom{rec['domain']}")
        buckets = [dom_name, "all", "long_ctx" if rec["seq_len"] >= 4096 else "short_ctx"]
        if rec["onpol"] >= 0.90:
            buckets.append("onpolicy_only")
        for b in buckets:
            s = stats[b]
            s[0] += n_b
            s[1] += c1
            s[2] += c12
            s[3] += c123

    out: dict[str, Any] = {}
    for k, (n_b, c1, c12, c123) in sorted(stats.items()):
        if n_b == 0:
            continue
        a1, a12, a123 = c1 / n_b, c12 / n_b, c123 / n_b
        out[k] = {"n_blocks": n_b, "al": round(1.0 + a1 + a12 + a123, 4), "a1": round(a1, 4), "a12": round(a12, 4), "a123": round(a123, 4)}
    model.train()
    return out


def compute_batch_loss(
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
    lambda_ce: float = 0.45,
    lambda_sel: float = 0.50,
) -> tuple[torch.Tensor, float, float]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden_pred = model.forward_blocks(h_tap, pos_ctx, anchor_ids, anchor_pos, token_embd, n_draft=3)
        logits_full = model.compute_logits(hidden_pred, lm_head, vocab_trim=None)

    logits_f32 = logits_full.float()
    log_p_dft = F.log_softmax(logits_f32, dim=-1)
    log_p_top = log_p_dft.gather(-1, t_ids)

    p_tgt = F.softmax(t_logits, dim=-1)
    log_p_tgt = torch.log(p_tgt.clamp_min(1e-12))

    kl_unary = (p_tgt * (log_p_tgt - log_p_top)).sum(dim=-1)
    ce_unary = -log_p_top[..., 0]
    loss_unary = (1.0 - lambda_ce) * kl_unary + lambda_ce * ce_unary

    with torch.no_grad():
        dft_top16 = torch.topk(logits_f32.detach(), k=16, dim=-1).indices
        dup_mask = (dft_top16.unsqueeze(-1) == t_ids.unsqueeze(-2)).any(dim=-1)
        cand_32 = torch.cat((t_ids, dft_top16), dim=-1)
        prev_true = torch.stack((anchor_ids, t_ids[:, 0, 0], t_ids[:, 1, 0]), dim=1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gates = model.candidate_selector.gate(hidden_pred)
        unary_cand = logits_f32.gather(-1, cand_32)
        scores_32 = model.candidate_selector.score_candidates(gates, prev_true, cand_32, unary_cand)

    scores_masked = scores_32.clone()
    scores_masked[..., 16:] = scores_masked[..., 16:].masked_fill(dup_mask, -1e4)
    log_p_sel = F.log_softmax(scores_masked, dim=-1)
    kl_sel = (p_tgt * (log_p_tgt - log_p_sel[..., :16])).sum(dim=-1)
    ce_sel = -log_p_sel[..., 0]
    loss_sel = (1.0 - lambda_ce) * kl_sel + lambda_ce * ce_sel

    total_pos = loss_unary + lambda_sel * loss_sel
    eff_w = slot_weights.view(1, 3) * chain_mask
    denom = eff_w.sum().clamp_min(1e-6)
    loss = (total_pos * eff_w).sum() / denom
    return loss, float((loss_unary * eff_w).sum().item() / denom.item()), float((loss_sel * eff_w).sum().item() / denom.item())


def save_bf16_safetensors(sd_like: dict[str, torch.Tensor], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in sd_like.items()}
    save_file(sd, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--l2sp-beta", type=float, default=5e-5)
    ap.add_argument("--lambda-ce", type=float, default=0.45)
    ap.add_argument("--lambda-sel", type=float, default=0.50)
    ap.add_argument("--max-blocks", type=int, default=64)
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

    # Build pure-on-policy-heavy balanced epoch pool
    train_epoch_pool = []
    for e in train_base:
        if e["_onpol"] >= 0.90:
            # Pure on-policy UD-IQ3_S rollout!
            rep = args.onpol_weight
        else:
            # High-agreement real multi-turn coding-agent window
            rep = 1
        train_epoch_pool.extend([e] * rep)

    dom_trn = defaultdict(int)
    onpol_trn = 0
    for e in train_epoch_pool:
        dom_trn[DOM_NAMES.get(e["domain"], str(e["domain"]))] += 1
        if e["_onpol"] >= 0.90:
            onpol_trn += 1
    dom_val = defaultdict(int)
    for e in val_entries:
        dom_val[DOM_NAMES.get(e["domain"], str(e["domain"]))] += 1

    print(
        f"Loaded {len(all_entries)} total -> {len(train_base)} filtered train ({len(train_epoch_pool)} weighted/epoch, "
        f"{100.0*onpol_trn/max(1,len(train_epoch_pool)):.1f}% pure on-policy) + {len(val_entries)} val",
        flush=True,
    )
    print(f"  train weighted mix: {dict(dom_trn)}", flush=True)
    print(f"  val mix           : {dict(dom_val)}", flush=True)

    device = torch.device("cuda")
    model = load_base_dflash2(device=device, dtype=torch.float32)
    token_embd, lm_head = load_frozen_target_tables(device=device)

    anchor_params = {
        name: p.detach().to(device=device, dtype=torch.bfloat16).clone()
        for name, p in model.named_parameters()
    }

    slot_w = torch.tensor([1.0, 0.75, 0.55], device=device, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()

    print("\n--- Step 0 Baseline Val AL (vocab_trim=98304) ---", flush=True)
    base_val = evaluate_al(model, val_entries, token_embd, lm_head, device, vocab_trim=98304)
    print(json.dumps(base_val, indent=2), flush=True)
    base_reason = base_val.get("reasoning", {}).get("al", 0.0)
    base_ptbr = base_val.get("pt_br", {}).get("al", 0.0)

    def score_val(v: dict[str, Any]) -> float:
        return (
            0.35 * v.get("coding", {}).get("al", 0.0)
            + 0.25 * v.get("tool_call", {}).get("al", 0.0)
            + 0.20 * v.get("reasoning", {}).get("al", 0.0)
            + 0.10 * v.get("pt_br", {}).get("al", 0.0)
            + 0.10 * v.get("long_ctx", {}).get("al", 0.0)
        )

    best_score = score_val(base_val)
    best_val = base_val
    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"step": 0, "epoch": 0.0, "val": base_val, "score": best_score}]

    # ZERO weight decay toward 0! Pure sparse-safe L2-SP anchor regularization!
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    total_windows = int(round(len(train_epoch_pool) * args.epochs))
    total_opt_steps = max(1, total_windows // args.grad_accum)
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_frac)))
    eval_every_steps = max(1, int(round((len(train_epoch_pool) * args.eval_every_frac) / args.grad_accum)))
    print(
        f"\nTraining plan: {args.epochs} epochs = {total_windows} windows -> {total_opt_steps} opt steps "
        f"(grad_accum={args.grad_accum}, lr={args.lr:.1e}->{args.min_lr:.1e}, l2sp={args.l2sp_beta:.1e}, wd=0.0)",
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
    accum_loss = 0.0
    accum_u = 0.0
    accum_s = 0.0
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
            loss, lu, ls = compute_batch_loss(
                model, h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, t_logits, chain_mask,
                token_embd, lm_head, slot_w, lambda_ce=args.lambda_ce, lambda_sel=args.lambda_sel
            )
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item())
            accum_u += lu
            accum_s += ls
            accum_cnt += 1
            win_seen += 1

            if accum_cnt == args.grad_accum or win_seen == total_windows:
                # Sparse-safe exact L2-SP anchor regularization
                if args.l2sp_beta > 0.0:
                    for name, p in model.named_parameters():
                        if p.grad is None:
                            continue
                        if "codebook" in name:
                            # ONLY anchor rows touched by non-zero gradient! Untouched rows stay bit-exact!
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

                if opt_step % 15 == 0 or opt_step == total_opt_steps:
                    dt = time.time() - t_start
                    ep_f = win_seen / float(len(train_epoch_pool))
                    print(
                        f"step {opt_step:4d}/{total_opt_steps} (ep {ep_f:.2f}) | "
                        f"loss={accum_loss/accum_cnt:.4f} (u={accum_u/accum_cnt:.4f}, sel={accum_s/accum_cnt:.4f}) | "
                        f"gnorm={grad_norm:.2f} | lr={cur_lr:.2e} | {dt:.0f}s",
                        flush=True,
                    )

                accum_cnt = 0
                accum_loss = 0.0
                accum_u = 0.0
                accum_s = 0.0

                if opt_step % eval_every_steps == 0 or opt_step == total_opt_steps:
                    ep_f = win_seen / float(len(train_epoch_pool))
                    val = evaluate_al(model, val_entries, token_embd, lm_head, device, vocab_trim=98304)
                    sc = score_val(val)
                    r_al = val.get("reasoning", {}).get("al", 0.0)
                    p_al = val.get("pt_br", {}).get("al", 0.0)
                    c_al = val.get("coding", {}).get("al", 0.0)
                    t_al = val.get("tool_call", {}).get("al", 0.0)
                    l_al = val.get("long_ctx", {}).get("al", 0.0)
                    no_regress = (r_al >= base_reason - 0.04) and (p_al >= base_ptbr - 0.04)
                    tag = ""
                    if sc > best_score and no_regress:
                        best_score = sc
                        best_val = val
                        best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        save_bf16_safetensors(best_sd_cpu, os.path.join(args.out_dir, "best.safetensors"))
                        tag = " *NEW BEST*"
                    print(
                        f"\n[EVAL step {opt_step} ep {ep_f:.2f}] score={sc:.4f} | "
                        f"code={c_al:.3f} tool={t_al:.3f} reason={r_al:.3f} ptbr={p_al:.3f} long={l_al:.3f} "
                        f"onpol={val.get('onpolicy_only',{}).get('al',0):.3f} all={val.get('all',{}).get('al',0):.3f}{tag}\n",
                        flush=True,
                    )
                    history.append({"step": opt_step, "epoch": round(ep_f, 3), "val": val, "score": sc})
                    json.dump(history, open(os.path.join(args.out_dir, "history.json"), "w"), indent=2)

    save_bf16_safetensors(model.state_dict(), os.path.join(args.out_dir, "last.safetensors"))

    # WiSE-FT anchor interpolation sweep on best_sd_cpu
    print("\n=== WiSE-FT Anchor Interpolation Sweep (alpha * best + (1-alpha) * base) ===", flush=True)
    wise_results = {}
    for alpha in [0.50, 0.65, 0.80, 0.90, 1.00]:
        interp_sd = {}
        for name, p_best in best_sd_cpu.items():
            p0 = anchor_params[name].float().cpu()
            interp_sd[name] = alpha * p_best + (1.0 - alpha) * p0
        model.load_state_dict({k: v.to(device) for k, v in interp_sd.items()}, strict=True)
        val = evaluate_al(model, val_entries, token_embd, lm_head, device, vocab_trim=98304)
        sc = score_val(val)
        wise_results[f"a{int(alpha*100):03d}"] = {"alpha": alpha, "score": round(sc, 4), "val": val}
        print(
            f"  alpha={alpha:.2f} | score={sc:.4f} | code={val.get('coding',{}).get('al',0):.3f} "
            f"tool={val.get('tool_call',{}).get('al',0):.3f} reason={val.get('reasoning',{}).get('al',0):.3f} "
            f"ptbr={val.get('pt_br',{}).get('al',0):.3f} long={val.get('long_ctx',{}).get('al',0):.3f}",
            flush=True,
        )
        if alpha in (0.65, 0.80):
            save_bf16_safetensors(interp_sd, os.path.join(args.out_dir, f"best_a{int(alpha*100):03d}.safetensors"))
    json.dump(wise_results, open(os.path.join(args.out_dir, "wise_ft.json"), "w"), indent=2)
    print("\nDone! Best Val:", json.dumps(best_val, indent=2), flush=True)


if __name__ == "__main__":
    main()
