"""Alternating Temporal (RoPE) and Cross-Variable Axial Transformer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from marketcausal_pfn.model.embeddings import RotaryEmbedding, apply_rope


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class MultiHeadAttention(nn.Module):
    """SDPA-backed Multi-Head Attention supporting optional RoPE and key masks."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        query: torch.Tensor,  # [N, Lq, D]
        key_value: torch.Tensor,  # [N, Lk, D]
        key_valid_mask: torch.Tensor | None = None,  # [N, Lk] bool (True = keep)
        rope: RotaryEmbedding | None = None,
    ) -> torch.Tensor:
        n, lq, _ = query.shape
        lk = key_value.shape[1]

        q = self.q_proj(query).view(n, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(n, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(n, lk, self.num_heads, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope(lq)
            q, k = apply_rope(q, k, cos, sin)

        attn_mask: torch.Tensor | None = None
        if key_valid_mask is not None:
            # SDPA boolean mask: True means attend, False means mask out
            attn_mask = key_valid_mask[:, None, None, :]

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(n, lq, self.d_model)
        return self.o_proj(out)


class AxialTransformerBlock(nn.Module):
    """Single Axial Transformer block:

    1. Temporal self-attention across T (per variable v) with RoPE.
    2. Cross-variable self-attention across V (per time step t) without column pos-enc.
    3. Anchor conditioning cross-attention (masked cleanly when no anchors exist).
    4. SwiGLU FFN.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_time = RMSNorm(d_model)
        self.attn_time = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.norm_var = RMSNorm(d_model)
        self.attn_var = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.norm_anc = RMSNorm(d_model)
        self.attn_anc = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,  # [B, T, V, D]
        t_mask: torch.Tensor,  # [B, T] bool
        v_mask: torch.Tensor,  # [B, V] bool
        rope: RotaryEmbedding,
        anc_tokens: torch.Tensor | None = None,  # [B, N_anc, D]
        anc_mask: torch.Tensor | None = None,  # [B, N_anc] bool
        anc_gate: torch.Tensor | None = None,  # [B] optional bounded precision gate in [0, 1]
    ) -> torch.Tensor:
        b, t, v, d = h.shape

        # 1. Temporal Self-Attention: [B*V, T, D]
        ht = self.norm_time(h).permute(0, 2, 1, 3).reshape(b * v, t, d)
        t_mask_exp = t_mask[:, None, :].expand(b, v, t).reshape(b * v, t)
        # Ensure padded rows never produce all-False softmax masks
        t_mask_safe = torch.where(
            t_mask_exp.any(dim=-1, keepdim=True),
            t_mask_exp,
            torch.ones_like(t_mask_exp),
        )
        out_t = self.attn_time(ht, ht, key_valid_mask=t_mask_safe, rope=rope)
        h = h + out_t.view(b, v, t, d).permute(0, 2, 1, 3)

        # 2. Cross-Variable Self-Attention: [B*T, V, D] (permutation-invariant!)
        hv = self.norm_var(h).reshape(b * t, v, d)
        v_mask_exp = v_mask[:, None, :].expand(b, t, v).reshape(b * t, v)
        v_mask_safe = torch.where(
            v_mask_exp.any(dim=-1, keepdim=True),
            v_mask_exp,
            torch.ones_like(v_mask_exp),
        )
        out_v = self.attn_var(hv, hv, key_valid_mask=v_mask_safe, rope=None)
        h = h + out_v.view(b, t, v, d)

        # 3. Anchor Conditioning Cross-Attention (only for episodes with >= 1 anchor)
        if anc_tokens is not None and anc_mask is not None and anc_mask.any():
            has_anc = anc_mask.any(dim=-1)  # [B]
            safe_anc_mask = torch.where(
                has_anc[:, None],
                anc_mask,
                torch.ones_like(anc_mask),
            )
            hq = self.norm_anc(h).reshape(b, t * v, d)
            out_a = self.attn_anc(hq, anc_tokens, key_valid_mask=safe_anc_mask, rope=None)
            gate = has_anc.to(dtype=h.dtype)
            if anc_gate is not None:
                gate = gate * anc_gate.to(dtype=h.dtype)
            out_a = out_a.view(b, t, v, d) * gate[:, None, None, None]
            h = h + out_a

        # 4. SwiGLU FFN
        h = h + self.ffn(self.norm_ffn(h))
        # Zero out padded variable columns to guarantee clean downstream pooling
        return h * v_mask[:, None, :, None].to(dtype=h.dtype)


class QueryDecoderBlock(nn.Module):
    """Cross-attention decoder block letting interventional queries attend to full memory."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_self = RMSNorm(d_model)
        self.attn_self = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.norm_cross = RMSNorm(d_model)
        self.attn_cross = MultiHeadAttention(d_model, num_heads, dropout=dropout)

        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,  # [B, N_qry, D]
        memory: torch.Tensor,  # [B, T*V, D]
        memory_mask: torch.Tensor,  # [B, T*V] bool
    ) -> torch.Tensor:
        q_norm = self.norm_self(q)
        q = q + self.attn_self(q_norm, q_norm)

        mem_mask_safe = torch.where(
            memory_mask.any(dim=-1, keepdim=True),
            memory_mask,
            torch.ones_like(memory_mask),
        )
        q = q + self.attn_cross(self.norm_cross(q), memory, key_valid_mask=mem_mask_safe)
        q = q + self.ffn(self.norm_ffn(q))
        return q
