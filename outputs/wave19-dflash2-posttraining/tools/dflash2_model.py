#!/usr/bin/env python3
"""Exact PyTorch implementation of RadixArk Qwen4-35B-A3B-DFlash2 matching llama.cpp
(src/models/dflash.cpp + src/models/dflash2.cpp + common/speculative.cpp) bit-for-bit.

State-dict keys match `model.safetensors` 1:1 (strict=True) so checkpoints save directly
to safetensors and convert cleanly to GGUF via reconvert_dflash2.py.
Frozen target `token_embd` and `lm_head` are passed externally (not in state_dict).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


@dataclass
class DFlash2Config:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    intermediate_size: int = 6144
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    sliding_window: int = 2048
    is_causal: bool = True
    block_size: int = 8
    num_target_layers: int = 5
    mask_token_id: int = 248077
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 1.0

    @classmethod
    def from_json(cls, path: str) -> "DFlash2Config":
        with open(path, "r") as f:
            raw = json.load(f)
        dc = raw["dflash_config"]
        return cls(
            hidden_size=raw["hidden_size"],
            vocab_size=raw["vocab_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            intermediate_size=raw["intermediate_size"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw["head_dim"],
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw["rope_theta"]),
            sliding_window=int(raw["sliding_window"]),
            is_causal=bool(raw.get("is_causal", True)),
            block_size=int(dc["block_size"]),
            num_target_layers=len(dc["target_layer_ids"]),
            mask_token_id=int(dc["mask_token_id"]),
            conv_kernel_size=int(dc["conv_kernel_size"]),
            conv_group_size=int(dc["conv_group_size"]),
            selector_rank=int(dc["selector_rank"]),
            selector_top_k=int(dc["selector_top_k"]),
            output_multiplier=float(dc.get("output_multiplier", 1.0) or 1.0),
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, rope_theta: float) -> torch.Tensor:
    """Apply NeoX-style RoPE.
    x: [..., head_dim] where positions broadcasts to x.shape[:-2] (or x.shape[:-1] if 2D).
    Here x is [..., n_heads, head_dim] and positions is [...].
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / head_dim)
    )
    # freqs: [..., 1, half]
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    cos = torch.cos(freqs).unsqueeze(-2)
    sin = torch.sin(freqs).unsqueeze(-2)
    xf = x.float()
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat((y0, y1), dim=-1).to(x.dtype)


class DynamicGroupedConv(nn.Module):
    """Exact match to llama_model_dflash::build_dflash2_conv (src/models/dflash2.cpp:53-116)."""

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        assert hidden_size % group_size == 0
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.n_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.n_groups, bias=False)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [M, B, H] -> [M, B, 2, K, n_groups]
        M, B, _ = hidden.shape
        dyn = self.kernel_projection(hidden)
        return dyn.view(M, B, 2, self.kernel_size, self.n_groups)

    def apply(self, hidden: torch.Tensor, dynamic: torch.Tensor, side: int) -> torch.Tensor:
        # hidden: [M, B, H], dynamic: [M, B, 2, K, n_groups]
        M, B, H = hidden.shape
        # coeffs_side: [M, B, K, n_groups] -> expand group_size contiguously -> [M, B, K, H]
        coeffs_side = dynamic[:, :, side, :, :].repeat_interleave(self.group_size, dim=-1)
        base_side = self.base_kernel[side].to(coeffs_side.dtype).view(1, 1, self.kernel_size, H)
        weight_all = coeffs_side + base_side  # [M, B, K, H]

        n_taps = min(self.kernel_size, B)
        out = hidden * weight_all[:, :, 0, :]
        for tap in range(1, n_taps):
            shifted = F.pad(hidden[:, :-tap, :], (0, 0, tap, 0))
            out = out + shifted * weight_all[:, :, tap, :]
        return out


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.rope_theta = cfg.rope_theta
        self.sliding_window = cfg.sliding_window
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def project_context_kv(self, inp_g: torch.Tensor, pos_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """inp_g: [L, H], pos_ctx: [L] -> K_inj, V_inj: [L, H_kv, D]."""
        L = inp_g.shape[0]
        k = self.k_proj(inp_g).view(L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(inp_g).view(L, self.num_kv_heads, self.head_dim)
        k = apply_rope_neox(self.k_norm(k), pos_ctx, self.rope_theta)
        return k, v

    def forward_blocks(
        self,
        x: torch.Tensor,
        k_inj: torch.Tensor,
        v_inj: torch.Tensor,
        pos_blk: torch.Tensor,
        ctx_mask: torch.Tensor,
        blk_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        x:        [M, B, H]
        k_inj:    [L, H_kv, D]
        v_inj:    [L, H_kv, D]
        pos_blk:  [M, B]
        ctx_mask: [M, B, L] bool (True = allowed)
        blk_mask: [B, B] bool (True = allowed, lower-triangular causal)
        """
        M, B, _ = x.shape
        L = k_inj.shape[0]
        H_q = self.num_heads
        H_kv = self.num_kv_heads
        D = self.head_dim

        q = self.q_proj(x).view(M, B, H_q, D)
        k_blk = self.k_proj(x).view(M, B, H_kv, D)
        v_blk = self.v_proj(x).view(M, B, H_kv, D)

        q = apply_rope_neox(self.q_norm(q), pos_blk, self.rope_theta)
        k_blk = apply_rope_neox(self.k_norm(k_blk), pos_blk, self.rope_theta)

        # Group queries into [H_kv, n_rep, M, B, D] to avoid repeating k_inj/v_inj
        q_g = q.view(M, B, H_kv, self.n_rep, D).permute(2, 3, 0, 1, 4)  # [H_kv, R, M, B, D]

        # Context scores: [H_kv, R*M*B, D] @ [H_kv, D, L] -> [H_kv, R, M, B, L]
        q_flat = q_g.reshape(H_kv, self.n_rep * M * B, D)
        k_inj_t = k_inj.permute(1, 2, 0).contiguous()  # [H_kv, D, L]
        s_ctx = torch.bmm(q_flat, k_inj_t).view(H_kv, self.n_rep, M, B, L).float() * self.scale
        s_ctx = s_ctx.masked_fill(~ctx_mask.view(1, 1, M, B, L), float("-inf"))

        # Intra-block scores: [H_kv, M, R*B, D] @ [H_kv, M, D, B] -> [H_kv, R, M, B, B]
        q_blk = q_g.permute(0, 2, 1, 3, 4).reshape(H_kv * M, self.n_rep * B, D)
        k_blk_t = k_blk.permute(2, 0, 3, 1).reshape(H_kv * M, D, B)
        s_blk = (
            torch.bmm(q_blk, k_blk_t)
            .view(H_kv, M, self.n_rep, B, B)
            .permute(0, 2, 1, 3, 4)
            .float()
            * self.scale
        )
        s_blk = s_blk.masked_fill(~blk_mask.view(1, 1, 1, B, B), float("-inf"))

        # Exact combined softmax over [L + B] keys
        s_all = torch.cat((s_ctx, s_blk), dim=-1)  # [H_kv, R, M, B, L+B]
        p_all = torch.softmax(s_all, dim=-1).to(x.dtype)

        p_ctx = p_all[..., :L].reshape(H_kv, self.n_rep * M * B, L)
        v_inj_h = v_inj.permute(1, 0, 2).contiguous()  # [H_kv, L, D]
        o_ctx = torch.bmm(p_ctx, v_inj_h).view(H_kv, self.n_rep, M, B, D)

        p_blk = p_all[..., L:].permute(0, 2, 1, 3, 4).reshape(H_kv * M, self.n_rep * B, B)
        v_blk_h = v_blk.permute(2, 0, 1, 3).reshape(H_kv * M, B, D)
        o_blk = (
            torch.bmm(p_blk, v_blk_h)
            .view(H_kv, M, self.n_rep, B, D)
            .permute(0, 2, 1, 3, 4)
        )

        out = (o_ctx + o_blk).permute(2, 3, 0, 1, 4).reshape(M, B, H_q * D)
        return self.o_proj(out)


class DFlash2MLP(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2Layer(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attention_conv = DynamicGroupedConv(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
        self.self_attn = DFlash2Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp_conv = DynamicGroupedConv(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
        self.mlp = DFlash2MLP(cfg)

    def forward_blocks(
        self,
        x: torch.Tensor,
        k_inj: torch.Tensor,
        v_inj: torch.Tensor,
        pos_blk: torch.Tensor,
        ctx_mask: torch.Tensor,
        blk_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.input_layernorm(x)
        attn_dyn = self.attention_conv.project(h)
        h = self.attention_conv.apply(h, attn_dyn, side=0)
        h = self.self_attn.forward_blocks(h, k_inj, v_inj, pos_blk, ctx_mask, blk_mask)
        h = self.attention_conv.apply(h, attn_dyn, side=1)
        x = x + h

        h = self.post_attention_layernorm(x)
        mlp_dyn = self.mlp_conv.project(h)
        h = self.mlp_conv.apply(h, mlp_dyn, side=0)
        h = self.mlp(h)
        h = self.mlp_conv.apply(h, mlp_dyn, side=1)
        return x + h


class CandidateSelector(nn.Module):
    """Exact match to build_dflash2_selector (src/models/dflash2.cpp:120-227)."""

    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))
        self.successor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))

    def gate(self, hidden_pred: torch.Tensor) -> torch.Tensor:
        return self.hidden_projection(hidden_pred)

    def score_candidates(
        self,
        gate: torch.Tensor,
        prev_ids: torch.Tensor,
        cand_ids: torch.Tensor,
        unary_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        gate:         [..., R]
        prev_ids:     [...] (single predecessor per position)
        cand_ids:     [..., C] (C candidates per position)
        unary_logits: [..., C] (float32 or bf16)
        Returns float32 scores [..., C]: unary + <succ[cand], prev[prev_id] * gate>.
        """
        prev_vec = F.embedding(prev_ids, self.predecessor_codebook)  # [..., R]
        cond = (prev_vec * gate).float()  # [..., R]
        succ_vec = F.embedding(cand_ids, self.successor_codebook).float()  # [..., C, R]
        pair = torch.einsum("...cr,...r->...c", succ_vec, cond)
        return unary_logits.float() + pair

    @torch.no_grad()
    def greedy_walk(
        self,
        unary_full_logits: torch.Tensor,
        hidden_pred: torch.Tensor,
        anchor_ids: torch.Tensor,
        top_k: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact match to common_speculative_impl_draft_dflash2::draft().
        unary_full_logits: [M, K, V]
        hidden_pred:       [M, K, H]
        anchor_ids:        [M]
        Returns:
          draft_tokens: [M, K] (int64)
          top_ids:      [M, K, top_k] (int64)
          chosen_scores:[M, K, top_k] (float32) scores along the chosen predecessor path
        """
        M, K, _ = unary_full_logits.shape
        top_vals, top_ids = torch.topk(unary_full_logits.float(), k=top_k, dim=-1)  # [M, K, top_k]
        gates = self.gate(hidden_pred)  # [M, K, R]

        draft_tokens = torch.empty((M, K), dtype=torch.long, device=unary_full_logits.device)
        chosen_scores = torch.empty((M, K, top_k), dtype=torch.float32, device=unary_full_logits.device)
        prev_ids = anchor_ids.long()
        for k in range(K):
            sc = self.score_candidates(gates[:, k, :], prev_ids, top_ids[:, k, :], top_vals[:, k, :])
            chosen_scores[:, k, :] = sc
            best_idx = torch.argmax(sc, dim=-1)  # [M]
            prev_ids = top_ids[torch.arange(M, device=top_ids.device), k, best_idx]
            draft_tokens[:, k] = prev_ids
        return draft_tokens, top_ids, chosen_scores


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(cfg.num_target_layers * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = nn.ModuleList([DFlash2Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.candidate_selector = CandidateSelector(cfg)

    def encode_context(
        self,
        h_tap: torch.Tensor,
        pos_ctx: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Project target layer taps [L, 5*2048] into per-layer injected KV caches."""
        if h_tap.ndim == 3:
            h_tap = h_tap.reshape(h_tap.shape[0], -1)
        inp_g = self.hidden_norm(self.fc(h_tap))
        kv_list = []
        for layer in self.layers:
            kv_list.append(layer.self_attn.project_context_kv(inp_g, pos_ctx))
        return kv_list

    def forward_blocks(
        self,
        h_tap: torch.Tensor,
        pos_ctx: torch.Tensor,
        anchor_ids: torch.Tensor,
        anchor_pos: torch.Tensor,
        token_embd: torch.Tensor,
        n_draft: int = 3,
    ) -> torch.Tensor:
        """Forward M noise blocks `[anchor, MASK, ..., MASK]` of length B = n_draft + 1
        attending over shared context KV `h_tap` (at `pos_ctx`) + causal intra-block KV.

        h_tap:      [L, 5, 2048] or [L, 10240]
        pos_ctx:    [L] int64
        anchor_ids: [M] int64
        anchor_pos: [M] int64
        token_embd: [V, 2048] frozen target embedding table
        Returns:
          hidden_pred: [M, n_draft, 2048] (final RMSNorm output for MASK positions 1..n_draft)
        """
        device = h_tap.device
        M = anchor_ids.shape[0]
        B = n_draft + 1

        kv_list = self.encode_context(h_tap, pos_ctx)

        # Build block token IDs [M, B]: [anchor, MASK, MASK, MASK]
        block_ids = torch.full((M, B), self.cfg.mask_token_id, dtype=torch.long, device=device)
        block_ids[:, 0] = anchor_ids.long()
        x = F.embedding(block_ids, token_embd).to(h_tap.dtype)  # [M, B, H]

        # Block positions [M, B]: anchor_pos + [0, 1, ..., n_draft]
        offsets = torch.arange(B, device=device, dtype=torch.long)
        pos_blk = anchor_pos.long().unsqueeze(1) + offsets.unsqueeze(0)  # [M, B]

        # Context mask [M, B, L]:
        # Injected context holds positions strictly before anchor_pos (0 .. pos0 - 1)
        # and within SWA: 0 <= pos_q - pos_k < sliding_window
        pos_k = pos_ctx.long().view(1, 1, -1)  # [1, 1, L]
        pos_q = pos_blk.unsqueeze(-1)  # [M, B, 1]
        a_pos = anchor_pos.long().view(M, 1, 1)  # [M, 1, 1]
        ctx_mask = (pos_k < a_pos) & ((pos_q - pos_k) < self.cfg.sliding_window)

        # Intra-block causal mask [B, B]
        if self.cfg.is_causal:
            blk_mask = torch.tril(torch.ones((B, B), dtype=torch.bool, device=device))
        else:
            blk_mask = torch.ones((B, B), dtype=torch.bool, device=device)

        for layer, (k_inj, v_inj) in zip(self.layers, kv_list):
            x = layer.forward_blocks(x, k_inj, v_inj, pos_blk, ctx_mask, blk_mask)

        out = self.norm(x)
        return out[:, 1:, :]  # [M, n_draft, H]

    def compute_logits(
        self,
        hidden_pred: torch.Tensor,
        lm_head: torch.Tensor,
        vocab_trim: Optional[int] = None,
    ) -> torch.Tensor:
        weight = lm_head[:vocab_trim] if vocab_trim is not None and vocab_trim > 0 else lm_head
        logits = F.linear(hidden_pred, weight.to(hidden_pred.dtype))
        if self.cfg.output_multiplier != 1.0:
            logits = logits * self.cfg.output_multiplier
        return logits


def load_frozen_target_tables(
    cache_dir: str = "/home/marco/Projects/dflash2-train/cache",
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load pre-extracted BF16 target token_embd and lm_head onto `device`."""
    emb_u16 = np.load(f"{cache_dir}/token_embd_bf16.npy")
    lm_u16 = np.load(f"{cache_dir}/lm_head_bf16.npy")
    token_embd = torch.from_numpy(emb_u16).view(torch.bfloat16).to(device=device, non_blocking=True)
    lm_head = torch.from_numpy(lm_u16).view(torch.bfloat16).to(device=device, non_blocking=True)
    return token_embd, lm_head


def load_base_dflash2(
    model_dir: str = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2",
    safetensors_path: Optional[str] = None,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> DFlash2DraftModel:
    cfg = DFlash2Config.from_json(f"{model_dir}/config.json")
    model = DFlash2DraftModel(cfg).to(dtype=dtype)
    st_path = safetensors_path or f"{model_dir}/model.safetensors"
    sd = load_file(st_path, device="cpu")
    model.load_state_dict(sd, strict=True)
    return model.to(device=device, dtype=dtype)
