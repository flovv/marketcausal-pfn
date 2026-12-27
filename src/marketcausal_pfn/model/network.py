"""Full MarketCausal-PFN neural network assembling backbone, decoder, and Riemann head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from marketcausal_pfn.model.axial_transformer import AxialTransformerBlock, QueryDecoderBlock, RMSNorm
from marketcausal_pfn.model.embeddings import (
    AnchorEncoder,
    CellInputEncoder,
    QueryEncoder,
    RotaryEmbedding,
)
from marketcausal_pfn.model.riemann_head import RiemannDistributionHead
from marketcausal_pfn.scm_prior.generator import EpisodeBatch


@dataclass
class ModelConfig:
    """Architecture hyperparameters for MarketCausal-PFN."""

    d_model: int = 256
    num_heads: int = 8
    d_ff: int = 1024  # SwiGLU hidden dim (~24M total params with 8+2 layers)
    num_layers: int = 8
    num_decoder_layers: int = 2
    num_buckets: int = 200
    border_min: float = -12.0
    border_max: float = 12.0
    num_roles: int = 5
    dropout: float = 0.0
    max_seq_len: int = 512
    anchor_encoder_version: str = "v1"
    anchor_se_scale: float = 0.25

    @classmethod
    def tiny(cls) -> ModelConfig:
        """Compact preset for fast CPU unit tests and smoke runs."""
        return cls(
            d_model=64,
            num_heads=4,
            d_ff=128,
            num_layers=2,
            num_decoder_layers=1,
            num_buckets=64,
            border_min=-10.0,
            border_max=10.0,
            dropout=0.0,
            max_seq_len=256,
        )


class MarketCausalPFN(nn.Module):
    """Amortized Bayesian Causal Foundation Model for Marketing Mix Modeling."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg

        self.cell_encoder = CellInputEncoder(c.d_model, num_roles=c.num_roles)
        self.rope = RotaryEmbedding(c.d_model // c.num_heads, max_seq_len=c.max_seq_len)
        self.anchor_encoder = AnchorEncoder(
            c.d_model,
            version=c.anchor_encoder_version,
            se_scale=c.anchor_se_scale,
        )
        self.query_encoder = QueryEncoder(c.d_model)

        self.backbone = nn.ModuleList(
            [
                AxialTransformerBlock(c.d_model, c.num_heads, c.d_ff, dropout=c.dropout)
                for _ in range(c.num_layers)
            ]
        )
        self.backbone_norm = RMSNorm(c.d_model)

        self.decoder = nn.ModuleList(
            [
                QueryDecoderBlock(c.d_model, c.num_heads, c.d_ff, dropout=c.dropout)
                for _ in range(c.num_decoder_layers)
            ]
        )
        self.head = RiemannDistributionHead(
            d_model=c.d_model,
            num_buckets=c.num_buckets,
            border_min=c.border_min,
            border_max=c.border_max,
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(
        self,
        x_obs: torch.Tensor,  # [B, T, V]
        x_mask: torch.Tensor,  # [B, T, V] bool
        t_mask: torch.Tensor,  # [B, T] bool
        v_type: torch.Tensor,  # [B, V] long
        anchors: torch.Tensor | None = None,  # [B, N_anc, 5]
        anchor_mask: torch.Tensor | None = None,  # [B, N_anc] bool
    ) -> torch.Tensor:
        """Encode observational panel (and optional experimental anchors) into memory [B, T, V, D]."""
        v_mask = v_type != 0  # ROLE_PAD = 0
        h = self.cell_encoder(x_obs, x_mask, v_type)

        anc_tokens: torch.Tensor | None = None
        anc_gate: torch.Tensor | None = None
        if anchors is not None and anchor_mask is not None and anchor_mask.any():
            # Permutation-invariant column summary using masked mean over valid time steps
            t_w = t_mask.to(dtype=h.dtype)
            t_w = t_w / t_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
            var_summary = torch.einsum("bt,btvd->bvd", t_w, h)
            anc_tokens = self.anchor_encoder(anchors, var_summary)
            if self.cfg.anchor_encoder_version == "v2_precision":
                prec = self.anchor_encoder.precision_weights(anchors)
                prec_valid = torch.where(anchor_mask, prec, torch.zeros_like(prec))
                anc_gate = prec_valid.max(dim=-1).values

        for block in self.backbone:
            h = block(
                h,
                t_mask,
                v_mask,
                self.rope,
                anc_tokens=anc_tokens,
                anc_mask=anchor_mask,
                anc_gate=anc_gate,
            )
        return self.backbone_norm(h)

    def decode_queries(
        self,
        memory: torch.Tensor,  # [B, T, V, D]
        t_mask: torch.Tensor,  # [B, T] bool
        v_type: torch.Tensor,  # [B, V] long
        queries: torch.Tensor,  # [B, N_qry, 4]
    ) -> torch.Tensor:
        """Decode interventional queries against encoded memory -> bucket logits [B, N_qry, K]."""
        b, t, v, d = memory.shape
        v_mask = v_type != 0
        q = self.query_encoder(queries, memory, t_mask)

        mem_flat = memory.reshape(b, t * v, d)
        mem_mask = (t_mask[:, :, None] & v_mask[:, None, :]).reshape(b, t * v)

        for dec_block in self.decoder:
            q = dec_block(q, mem_flat, mem_mask)
        return self.head(q)

    def forward(
        self,
        x_obs: torch.Tensor,
        x_mask: torch.Tensor,
        t_mask: torch.Tensor,
        v_type: torch.Tensor,
        queries: torch.Tensor,
        anchors: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        memory = self.encode(x_obs, x_mask, t_mask, v_type, anchors=anchors, anchor_mask=anchor_mask)
        return self.decode_queries(memory, t_mask, v_type, queries)

    def forward_batch(self, batch: EpisodeBatch) -> torch.Tensor:
        return self.forward(
            x_obs=batch.x_obs,
            x_mask=batch.x_mask,
            t_mask=batch.t_mask,
            v_type=batch.v_type,
            queries=batch.queries,
            anchors=batch.anchors,
            anchor_mask=batch.anchor_mask,
        )
