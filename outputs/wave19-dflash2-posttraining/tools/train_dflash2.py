#!/usr/bin/env python3
"""WS-19C: On-Policy Post-Training of Qwen4-35B-A3B-DFlash2 on AMD RX 7900 XT (ROCm).

Key design invariants (verified 100.00% top-1 / 0.999999 cos parity with llama.cpp):
  - Frozen target token_embd (Q5_K dequant) and lm_head (Q6_K dequant) -> preserves VocabTrim=98304.
  - Exact K=3 block-causal + SWA=2048 packed multi-block forward over harvested UD-IQ3_S h_tap.
  - Acceptance-aligned decay w=[1.0, 0.70, 0.49] across offsets k=1,2,3.
  - Joint Unary (top-16 KL + hard CE over full 248,320 vocab) + Pairwise CandidateSelector loss
    (32-candidate union of target top-16 + live draft top-16 hard negatives).
  - Exact L2-SP anchor regularization toward base model.safetensors (anti-forgetting).
  - Periodic exact simulated greedy AL evaluation (with vocab_trim=98304) broken down by domain
    and long-context depth.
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


def read_window_record(data_dir: str, entry: dict[str, Any]) -> dict[str, Any]:
    path = os.path.join(data_dir, entry["shard"])
    with open(path, "rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["bytes"])

    off = 0
    magic, sample_id, domain_id, split_id, pos_start, win_len, n_sup, top_k = struct.unpack_from("<8I", raw, off)
    assert magic == MAGIC, f"Bad magic {hex(magic)}"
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
    assert off == len(raw)

    # Map local position -> index in sup_pos for O(1) contiguous 3-step anchor lookup
    pos_to_sup = np.full(win_len, -1, dtype=np.int32)
    pos_to_sup[sup_pos] = np.arange(n_sup, dtype=np.int32)

    # Valid anchors a in [1 .. win_len - 4] where a+1, a+2, a+3 are all supervised
    valid_anchors = []
    for a in range(1, win_len - 3):
        if pos_to_sup[a + 1] >= 0 and pos_to_sup[a + 2] >= 0 and pos_to_sup[a + 3] >= 0:
            valid_anchors.append(a)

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
    }


def sample_anchors(rec: dict[str, Any], max_blocks: int, rng: random.Random, deterministic: bool = False) -> np.ndarray:
    va = rec["valid_anchors"]
    if len(va) <= max_blocks:
        return va
    if deterministic:
        idxs = np.linspace(0, len(va) - 1, max_blocks, dtype=np.int64)
        return va[idxs]
    # Strided random phase coverage so each pass spans the whole turn evenly
    stride = len(va) / float(max_blocks)
    phase = rng.uniform(0.0, stride)
    idxs = np.clip((phase + np.arange(max_blocks) * stride).astype(np.int64), 0, len(va) - 1)
    idxs = np.unique(idxs)
    return va[idxs]


def prepare_window_tensors(rec: dict[str, Any], anchors: np.ndarray, device: torch.device):
    pos_start = rec["pos_start"]
    win_len = rec["win_len"]
    h_tap = torch.from_numpy(rec["h_tap"]).to(device=device, dtype=torch.bfloat16, non_blocking=True)
    pos_ctx = torch.arange(pos_start, pos_start + win_len, device=device, dtype=torch.long)

    # Anchor token IDs & absolute positions
    anchor_ids = torch.from_numpy(rec["tokens"][anchors]).to(device=device, dtype=torch.long)
    anchor_pos = torch.from_numpy(anchors + pos_start).to(device=device, dtype=torch.long)

    # Gather teacher_ids [M, 3, 16] and teacher_logits [M, 3, 16] for a+1, a+2, a+3
    p2s = rec["pos_to_sup"]
    sup_idx = np.stack([p2s[anchors + 1], p2s[anchors + 2], p2s[anchors + 3]], axis=1)  # [M, 3]
    t_ids_np = rec["teacher_ids"][sup_idx]  # [M, 3, 16]
    # Exact on-policy chain mask: slot 0 always exact; slot 1 exact iff tokens[a+1] == tgt_top1[a+1];
    # slot 2 exact iff both a+1 and a+2 matched tgt_top1 (eliminates off-policy multi-step noise).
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
    data_dir: str,
    token_embd: torch.Tensor,
    lm_head: torch.Tensor,
    device: torch.device,
    vocab_trim: int = 98304,
    max_blocks_per_win: int = 64,
) -> dict[str, Any]:
    model.eval()
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # [n_blocks, m1, m12, m123]
    rng = random.Random(0)

    for entry in val_entries:
        rec = read_window_record(data_dir, entry)
        if len(rec["valid_anchors"]) == 0:
            continue
        anchors = sample_anchors(rec, max_blocks_per_win, rng, deterministic=True)
        h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, _, chain_mask = prepare_window_tensors(rec, anchors, device)

        # Restrict AL eval strictly to 3-step on-policy chains (chain_mask[:, 2] == 1) when available
        onpol = chain_mask[:, 2] > 0.5
        if int(onpol.sum().item()) >= 4:
            anchor_ids = anchor_ids[onpol]
            anchor_pos = anchor_pos[onpol]
            t_ids = t_ids[onpol]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden_pred = model.forward_blocks(h_tap, pos_ctx, anchor_ids, anchor_pos, token_embd, n_draft=3)
            logits = model.compute_logits(hidden_pred, lm_head, vocab_trim=vocab_trim)
            draft_toks, _, _ = model.candidate_selector.greedy_walk(logits, hidden_pred, anchor_ids, top_k=16)

        tgt_greedy = t_ids[:, :, 0]  # [M, 3]
        eq = draft_toks == tgt_greedy
        m1 = eq[:, 0]
        m12 = m1 & eq[:, 1]
        m123 = m12 & eq[:, 2]

        n_b = int(anchor_ids.shape[0])
        c1, c12, c123 = int(m1.sum().item()), int(m12.sum().item()), int(m123.sum().item())

        dom_name = DOM_NAMES.get(rec["domain"], f"dom{rec['domain']}")
        for bucket in (dom_name, "all", "long_ctx" if rec["seq_len"] >= 4096 else "short_ctx"):
            s = stats[bucket]
            s[0] += n_b
            s[1] += c1
            s[2] += c12
            s[3] += c123

    out: dict[str, Any] = {}
    for k, (n_b, c1, c12, c123) in sorted(stats.items()):
        if n_b == 0:
            continue
        a1 = c1 / n_b
        a12 = c12 / n_b
        a123 = c123 / n_b
        al = 1.0 + a1 + a12 + a123
        out[k] = {
            "n_blocks": n_b,
            "al": round(al, 4),
            "a1": round(a1, 4),
            "a12": round(a12, 4),
            "a123": round(a123, 4),
        }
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
    lambda_ce: float = 0.25,
    lambda_sel: float = 0.50,
) -> tuple[torch.Tensor, float, float]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden_pred = model.forward_blocks(h_tap, pos_ctx, anchor_ids, anchor_pos, token_embd, n_draft=3)
        logits_full = model.compute_logits(hidden_pred, lm_head, vocab_trim=None)  # [M, 3, V]

    logits_f32 = logits_full.float()
    log_p_dft = F.log_softmax(logits_f32, dim=-1)  # [M, 3, V]
    log_p_top = log_p_dft.gather(-1, t_ids)  # [M, 3, 16]

    p_tgt = F.softmax(t_logits, dim=-1)  # [M, 3, 16]
    log_p_tgt = torch.log(p_tgt.clamp_min(1e-12))

    kl_unary = (p_tgt * (log_p_tgt - log_p_top)).sum(dim=-1)  # [M, 3]
    ce_unary = -log_p_top[..., 0]  # [M, 3]
    loss_unary = (1.0 - lambda_ce) * kl_unary + lambda_ce * ce_unary  # [M, 3]

    # Pairwise candidate_selector supervision over 32-candidate union (target top-16 + draft top-16)
    with torch.no_grad():
        dft_top16 = torch.topk(logits_f32.detach(), k=16, dim=-1).indices  # [M, 3, 16]
        dup_mask = (dft_top16.unsqueeze(-1) == t_ids.unsqueeze(-2)).any(dim=-1)  # [M, 3, 16]
        cand_32 = torch.cat((t_ids, dft_top16), dim=-1)  # [M, 3, 32]
        prev_true = torch.stack((anchor_ids, t_ids[:, 0, 0], t_ids[:, 1, 0]), dim=1)  # [M, 3]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gates = model.candidate_selector.gate(hidden_pred)  # [M, 3, R]
        unary_cand = logits_f32.gather(-1, cand_32)  # [M, 3, 32]
        scores_32 = model.candidate_selector.score_candidates(gates, prev_true, cand_32, unary_cand)  # [M, 3, 32]

    # Mask duplicate candidates in slots 16..31
    scores_masked = scores_32.clone()
    scores_masked[..., 16:] = scores_masked[..., 16:].masked_fill(dup_mask, -1e4)
    log_p_sel = F.log_softmax(scores_masked, dim=-1)  # [M, 3, 32]
    kl_sel = (p_tgt * (log_p_tgt - log_p_sel[..., :16])).sum(dim=-1)
    ce_sel = -log_p_sel[..., 0]
    loss_sel = (1.0 - lambda_ce) * kl_sel + lambda_ce * ce_sel  # [M, 3]

    total_pos = loss_unary + lambda_sel * loss_sel  # [M, 3]
    eff_w = slot_weights.view(1, 3) * chain_mask  # [M, 3]
    loss = (total_pos * eff_w).sum() / eff_w.sum().clamp_min(1e-6)
    u_mean = float(((loss_unary * eff_w).sum() / eff_w.sum().clamp_min(1e-6)).item())
    s_mean = float(((loss_sel * eff_w).sum() / eff_w.sum().clamp_min(1e-6)).item())
    return loss, u_mean, s_mean


def save_bf16_safetensors(model, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/marco/Projects/dflash2-train/harvested")
    ap.add_argument("--out-dir", default="/home/marco/Projects/dflash2-train/checkpoints/w19_run1")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=1.5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--l2sp-beta", type=float, default=1e-4)
    ap.add_argument("--lambda-ce", type=float, default=0.25)
    ap.add_argument("--lambda-sel", type=float, default=0.50)
    ap.add_argument("--max-blocks", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every-frac", type=float, default=0.25)
    ap.add_argument("--replay-oversample", type=int, default=2, help="Oversample factor for reasoning+pt_br train windows")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    index_path = os.path.join(args.data_dir, "index.jsonl")
    entries = [json.loads(ln) for ln in open(index_path) if ln.strip()]
    train_base = [e for e in entries if e["split"] == 0]
    val_entries = [e for e in entries if e["split"] == 1]

    # Build domain-balanced training schedule per epoch (ensure >=25% reasoning+PT-BR replay)
    train_epoch_pool = []
    for e in train_base:
        rep = args.replay_oversample if e["domain"] in (2, 3) else 1
        train_epoch_pool.extend([e] * rep)

    dom_trn = defaultdict(int)
    for e in train_epoch_pool:
        dom_trn[DOM_NAMES.get(e["domain"], str(e["domain"]))] += 1
    dom_val = defaultdict(int)
    for e in val_entries:
        dom_val[DOM_NAMES.get(e["domain"], str(e["domain"]))] += 1

    print(f"Loaded {len(train_base)} base train ({len(train_epoch_pool)} balanced/epoch) + {len(val_entries)} val windows", flush=True)
    print(f"  train balanced mix: {dict(dom_trn)}", flush=True)
    print(f"  val mix           : {dict(dom_val)}", flush=True)

    device = torch.device("cuda")
    # Load FP32 master weights on GPU for crisp AdamW updates under BF16 autocast
    model = load_base_dflash2(device=device, dtype=torch.float32)
    token_embd, lm_head = load_frozen_target_tables(device=device)

    # Keep frozen BF16 base anchor weights for exact L2-SP regularization
    anchor_params = {
        name: p.detach().to(device=device, dtype=torch.bfloat16).clone()
        for name, p in model.named_parameters()
    }

    # Decay weights w = [1.0, 0.70, 0.49] normalized
    slot_w = torch.tensor([1.0, 0.70, 0.49], device=device, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()

    # Step 0 baseline validation
    print("\n--- Step 0 Baseline Val AL (vocab_trim=98304) ---", flush=True)
    base_val = evaluate_al(model, val_entries, args.data_dir, token_embd, lm_head, device, vocab_trim=98304)
    print(json.dumps(base_val, indent=2), flush=True)
    base_reason_al = base_val.get("reasoning", {}).get("al", 0.0)
    base_ptbr_al = base_val.get("pt_br", {}).get("al", 0.0)

    def score_val(v: dict[str, Any]) -> float:
        # Target metric: weighted coding + tool_call + reasoning + pt_br (matches Wave 19 objective)
        c = v.get("coding", {}).get("al", 0.0)
        t = v.get("tool_call", {}).get("al", 0.0)
        r = v.get("reasoning", {}).get("al", 0.0)
        p = v.get("pt_br", {}).get("al", 0.0)
        return 0.40 * c + 0.25 * t + 0.20 * r + 0.15 * p

    best_score = score_val(base_val)
    best_val = base_val
    history = [{"step": 0, "epoch": 0.0, "val": base_val, "score": best_score}]

    # Optimizer: AdamW with decoupled weight decay ONLY on 2D+ weights (not norms/1D), plus exact L2-SP
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and "norm" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    total_windows = int(round(len(train_epoch_pool) * args.epochs))
    total_opt_steps = max(1, total_windows // args.grad_accum)
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_frac)))
    eval_every_steps = max(1, int(round((len(train_epoch_pool) * args.eval_every_frac) / args.grad_accum)))
    print(
        f"\nTraining plan: {args.epochs} epochs = {total_windows} windows -> {total_opt_steps} opt steps "
        f"(grad_accum={args.grad_accum}, warmup={warmup_steps}, eval_every={eval_every_steps} steps)",
        flush=True,
    )

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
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

    epoch_idx = 0
    while win_seen < total_windows:
        epoch_list = list(train_epoch_pool)
        rng.shuffle(epoch_list)
        epoch_idx += 1

        for entry in epoch_list:
            if win_seen >= total_windows:
                break
            rec = read_window_record(args.data_dir, entry)
            if len(rec["valid_anchors"]) == 0:
                continue
            anchors = sample_anchors(rec, args.max_blocks, rng, deterministic=False)
            h_tap, pos_ctx, anchor_ids, anchor_pos, t_ids, t_logits, chain_mask = prepare_window_tensors(
                rec, anchors, device
            )

            loss, lu, ls = compute_batch_loss(
                model,
                h_tap,
                pos_ctx,
                anchor_ids,
                anchor_pos,
                t_ids,
                t_logits,
                chain_mask,
                token_embd,
                lm_head,
                slot_w,
                lambda_ce=args.lambda_ce,
                lambda_sel=args.lambda_sel,
            )
            (loss / args.grad_accum).backward()

            accum_loss += float(loss.item())
            accum_u += lu
            accum_s += ls
            accum_cnt += 1
            win_seen += 1

            if accum_cnt == args.grad_accum or win_seen == total_windows:
                # Exact L2-SP anchor regularization gradient before clipping
                if args.l2sp_beta > 0.0:
                    for name, p in model.named_parameters():
                        if p.grad is not None:
                            p.grad.add_(p.data - anchor_params[name].float(), alpha=args.l2sp_beta)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                cur_lr = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 5 == 0 or opt_step == total_opt_steps:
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
                    val = evaluate_al(model, val_entries, args.data_dir, token_embd, lm_head, device, vocab_trim=98304)
                    sc = score_val(val)
                    r_al = val.get("reasoning", {}).get("al", 0.0)
                    p_al = val.get("pt_br", {}).get("al", 0.0)
                    c_al = val.get("coding", {}).get("al", 0.0)
                    t_al = val.get("tool_call", {}).get("al", 0.0)
                    l_al = val.get("long_ctx", {}).get("al", 0.0)
                    no_regress = (r_al >= base_reason_al - 0.05) and (p_al >= base_ptbr_al - 0.05)
                    tag = ""
                    if sc > best_score and no_regress:
                        best_score = sc
                        best_val = val
                        save_bf16_safetensors(model, os.path.join(args.out_dir, "best.safetensors"))
                        tag = " *NEW BEST*"
                    print(
                        f"\n[EVAL step {opt_step} ep {ep_f:.2f}] score={sc:.4f} | "
                        f"code={c_al:.3f} tool={t_al:.3f} reason={r_al:.3f} ptbr={p_al:.3f} long={l_al:.3f} "
                        f"all={val.get('all',{}).get('al',0):.3f}{tag}\n",
                        flush=True,
                    )
                    history.append({"step": opt_step, "epoch": round(ep_f, 3), "val": val, "score": sc})
                    with open(os.path.join(args.out_dir, "history.json"), "w") as hf:
                        json.dump(history, hf, indent=2)

    save_bf16_safetensors(model, os.path.join(args.out_dir, "last.safetensors"))
    print("\n=== Training Complete ===", flush=True)
    print("Base Val:", json.dumps(base_val, indent=2), flush=True)
    print("Best Val:", json.dumps(best_val, indent=2), flush=True)


if __name__ == "__main__":
    main()
