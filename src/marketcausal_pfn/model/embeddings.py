"""Input cell encoders, Rotary Positional Embeddings (RoPE), anchor and query encoders."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """1D Rotary Positional Embedding applied exclusively along the temporal axis T."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # [T, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(max(seq_len, self.cos_cached.shape[0] * 2))
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query/key tensors of shape [B, H, T, head_dim]."""
    cos_b = cos[None, None, :, :].to(dtype=q.dtype)
    sin_b = sin[None, None, :, :].to(dtype=q.dtype)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class CellInputEncoder(nn.Module):
    """Encodes each scalar cell (t, v) without variable positional encodings.

    Omitting column positional encodings guarantees exact permutation invariance
    across arbitrary media channel orderings.
    """

    def __init__(self, d_model: int, num_roles: int = 5) -> None:
        super().__init__()
        self.value_proj = nn.Linear(2, d_model)  # [value, is_observed]
        self.role_emb = nn.Embedding(num_roles, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x_obs: torch.Tensor,  # [B, T, V]
        x_mask: torch.Tensor,  # [B, T, V] bool
        v_type: torch.Tensor,  # [B, V] long
    ) -> torch.Tensor:
        obs_float = x_mask.to(dtype=x_obs.dtype)
        clean_x = torch.where(x_mask, x_obs, torch.zeros_like(x_obs))
        cell_feats = torch.stack([clean_x, obs_float], dim=-1)  # [B, T, V, 2]
        h = self.value_proj(cell_feats) + self.role_emb(v_type)[:, None, :, :]
        return self.norm(h)


class AnchorEncoder(nn.Module):
    """Encodes experimental anchor tuples in a channel-permutation-invariant way.

    Each anchor tuple is (var_idx, t_start_norm, t_end_norm, multiplier, lift_hat, lift_se).
    The variable identity is injected by gathering the learned column embedding
    at `var_idx` rather than embedding the raw integer index.
    """

    def __init__(self, d_model: int, version: str = "v1", se_scale: float = 0.25) -> None:
        super().__init__()
        if version not in ("v1", "v2_precision"):
            raise ValueError(f"Unknown AnchorEncoder version: {version!r}")
        self.version = version
        self.se_scale = float(se_scale)
        in_dim = 6 if version == "v2_precision" else 5
        self.scalar_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def precision_weights(self, anchors: torch.Tensor) -> torch.Tensor:
        """Bounded precision weights in (0, 1] for experimental anchors [B, N_anc]."""
        if self.version != "v2_precision":
            return torch.ones(anchors.shape[:2], device=anchors.device, dtype=anchors.dtype)
        se_scaled = anchors[:, :, 5].clamp(min=1e-4) / self.se_scale
        return 1.0 / (1.0 + se_scaled * se_scaled)

    def forward(
        self,
        anchors: torch.Tensor,  # [B, N_anc, 6]
        var_summary: torch.Tensor,  # [B, V, D] permutation-invariant column summaries
    ) -> torch.Tensor:
        b, n_anc, _ = anchors.shape
        v = var_summary.shape[1]
        var_idx = anchors[:, :, 0].long().clamp(0, v - 1)  # [B, N_anc]
        gather_idx = var_idx.unsqueeze(-1).expand(b, n_anc, var_summary.shape[-1])
        col_emb = torch.gather(var_summary, dim=1, index=gather_idx)

        t_start = anchors[:, :, 1]
        t_end = anchors[:, :, 2]
        mult = anchors[:, :, 3]
        if self.version == "v2_precision":
            lift_hat = torch.asinh(anchors[:, :, 4])
            se_scaled = anchors[:, :, 5].clamp(min=1e-4) / self.se_scale
            prec = 1.0 / (1.0 + se_scaled * se_scaled)
            log1p_se = torch.log1p(se_scaled).clamp(max=4.0)
            feats = torch.stack([t_start, t_end, mult, lift_hat, prec, log1p_se], dim=-1)
        else:
            lift_hat = anchors[:, :, 4]
            lift_se = torch.log(anchors[:, :, 5].clamp(min=1e-4))
            feats = torch.stack([t_start, t_end, mult, lift_hat, lift_se], dim=-1)
        return self.norm(self.scalar_proj(feats) + self.var_proj(col_emb))


class QueryEncoder(nn.Module):
    """Encodes interventional do-queries (var_idx, t_start_norm, t_end_norm, multiplier)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.scalar_proj = nn.Sequential(
            nn.Linear(4, d_model),  # [t_start_norm, t_end_norm, multiplier, window_len_norm]
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.win_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        queries: torch.Tensor,  # [B, N_qry, 4]
        memory: torch.Tensor,  # [B, T, V, D]
        t_mask: torch.Tensor,  # [B, T] bool
    ) -> torch.Tensor:
        b, t, v, d = memory.shape
        n_qry = queries.shape[1]
        var_idx = queries[:, :, 0].long().clamp(0, v - 1)  # [B, N_qry]
        t_start = queries[:, :, 1].clamp(0.0, 1.0)
        t_end = queries[:, :, 2].clamp(0.0, 1.0)
        mult = queries[:, :, 3]
        win_len = (t_end - t_start).clamp(min=0.0)

        # Gather queried variable's trajectory [B, N_qry, T, D]
        mem_perm = memory.permute(0, 2, 1, 3)  # [B, V, T, D]
        g_idx = var_idx[:, :, None, None].expand(b, n_qry, t, d)
        var_traj = torch.gather(mem_perm, dim=1, index=g_idx)

        # Soft/hard window pooling across [t_start, t_end + carryover margin]
        t_coords = torch.linspace(0.0, 1.0, steps=t, device=memory.device, dtype=memory.dtype)
        carry_margin = min(8.0 / max(t - 1, 1), 0.2)
        in_win = (t_coords[None, None, :] >= (t_start[:, :, None] - 1e-4)) & (
            t_coords[None, None, :] <= (t_end[:, :, None] + carry_margin + 1e-4)
        )
        win_mask = in_win & t_mask[:, None, :]
        # Fallback to all valid time steps if rounding produced an empty window
        empty = ~win_mask.any(dim=-1, keepdim=True)
        win_mask = torch.where(empty, t_mask[:, None, :], win_mask)
        weights = win_mask.to(dtype=memory.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pooled = torch.einsum("bqt,bqtd->bqd", weights, var_traj)

        feats = torch.stack([t_start, t_end, mult, win_len], dim=-1)
        return self.norm(self.scalar_proj(feats) + self.win_proj(pooled))


def sinusoidal_time_embedding(num_steps: int, dim: int, device: torch.device) -> torch.Tensor:
    """Utility sinusoidal time embedding (available for alternative experiments)."""
    pos = torch.arange(num_steps, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(num_steps, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
