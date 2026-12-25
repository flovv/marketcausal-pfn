"""Riemann (Bar) Distribution Head for Posterior Predictive Distributions (PPD)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RiemannDistributionHead(nn.Module):
    """Full-support Riemann (Bar) distribution over continuous target buckets.

    Outputs logits over `num_buckets` contiguous bins covering `[border_min, border_max]`,
    with exact continuous NLL loss, optional CRPS auxiliary loss, mean, and exact CDF
    inversion for credible intervals.
    """

    def __init__(
        self,
        d_model: int,
        num_buckets: int = 200,
        border_min: float = -12.0,
        border_max: float = 12.0,
        borders: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        if borders is None:
            # Hybrid spacing: denser near 0 where most normalized lifts reside
            u = torch.linspace(-1.0, 1.0, num_buckets + 1, dtype=torch.float32)
            # Smooth cubic warp preserves monotonicity and broad tail support
            warped = 0.45 * u + 0.55 * (u**3)
            scale = max(abs(border_min), abs(border_max))
            borders = warped * scale
        if borders.numel() != num_buckets + 1:
            raise ValueError(f"Expected {num_buckets + 1} borders, got {borders.numel()}")
        self.register_buffer("borders", borders.clone().detach().float())
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_buckets),
        )

    @property
    def widths(self) -> torch.Tensor:
        return (self.borders[1:] - self.borders[:-1]).clamp(min=1e-6)

    @property
    def centers(self) -> torch.Tensor:
        return 0.5 * (self.borders[1:] + self.borders[:-1])

    @classmethod
    def fit_borders_from_samples(
        cls,
        samples: np.ndarray,
        num_buckets: int = 200,
        tail_pad: float = 1.25,
        zero_eps: float = 1e-4,
    ) -> torch.Tensor:
        """Compute strictly increasing quantile-based bucket borders from prior targets.

        Separates exact/near zeros into a single central bucket ``[-zero_eps, +zero_eps]``
        so duplicate zeros cannot collapse dozens of adjacent buckets into ``1e-4`` slivers.
        """
        flat = np.asarray(samples, dtype=np.float64).ravel()
        flat = flat[np.isfinite(flat)]
        if flat.size < num_buckets:
            raise ValueError("Need more samples than num_buckets to estimate quantile borders.")

        neg = flat[flat < -zero_eps]
        pos = flat[flat > zero_eps]
        n_nonzero = neg.size + pos.size

        # Fall back to standard quantiles if there are very few zeros or almost all zeros
        if n_nonzero < num_buckets or (flat.size - n_nonzero) < max(5, int(0.01 * flat.size)):
            qs = np.linspace(0.0, 100.0, num_buckets + 1)
            borders = np.percentile(flat, qs)
        else:
            # Reserve 1 bucket for [-zero_eps, +zero_eps]; split remaining K-1 proportionally
            rem = num_buckets - 1
            n_neg = int(round(rem * (neg.size / n_nonzero)))
            n_neg = max(1, min(rem - 1, n_neg)) if neg.size > 0 and pos.size > 0 else (rem if pos.size == 0 else 0)
            n_pos = rem - n_neg

            neg_edges = (
                np.percentile(neg, np.linspace(0.0, 100.0, n_neg + 1))[:-1]
                if n_neg > 0
                else np.array([], dtype=np.float64)
            )
            pos_edges = (
                np.percentile(pos, np.linspace(0.0, 100.0, n_pos + 1))[1:]
                if n_pos > 0
                else np.array([], dtype=np.float64)
            )
            borders = np.concatenate([neg_edges, np.array([-zero_eps, zero_eps]), pos_edges])

        std = max(float(np.std(flat)), 0.5)
        borders[0] -= tail_pad * std
        borders[-1] += tail_pad * std

        # Enforce strictly increasing spacing without collapsing buckets
        min_gap = 1e-4
        for i in range(1, len(borders)):
            if borders[i] <= borders[i - 1] + min_gap:
                borders[i] = borders[i - 1] + min_gap
        return torch.tensor(borders, dtype=torch.float32)

    def set_borders(self, borders: torch.Tensor) -> None:
        """Replace bucket borders in-place (preserving device and buffer registration)."""
        if borders.numel() != self.num_buckets + 1:
            raise ValueError(f"Expected {self.num_buckets + 1} borders, got {borders.numel()}")
        self.borders.copy_(borders.to(device=self.borders.device, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map query hidden states [..., D] -> bucket logits [..., K]."""
        return self.proj(h)

    def nll_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Exact continuous Negative Log-Likelihood: -log (p_bucket / width_bucket) in fp32."""
        flat_logits = logits.reshape(-1, self.num_buckets).float()
        flat_y = targets.reshape(-1).float()
        borders = self.borders.float()
        widths = self.widths.float()
        bucket_idx = torch.bucketize(flat_y, borders[1:-1], right=False).clamp(
            0, self.num_buckets - 1
        )
        log_probs = F.log_softmax(flat_logits, dim=-1)
        log_widths = torch.log(widths)
        selected_log_density = log_probs.gather(1, bucket_idx[:, None]).squeeze(1) - log_widths[
            bucket_idx
        ]
        return -selected_log_density.mean()

    def crps_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Differentiable bucketed CRPS approximation computed in fp32."""
        flat_logits = logits.reshape(-1, self.num_buckets).float()
        flat_y = targets.reshape(-1, 1).float()
        probs = F.softmax(flat_logits, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)  # [N, K]
        centers = self.centers.float()[None, :]
        widths = self.widths.float()[None, :]
        indicator = (centers >= flat_y).float()
        return ((cdf - indicator).pow(2) * widths).sum(dim=-1).mean()

    def loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        crps_weight: float = 0.0,
    ) -> torch.Tensor:
        """Combined exact NLL + optional CRPS loss."""
        nll = self.nll_loss(logits, targets)
        if crps_weight > 0.0:
            return nll + crps_weight * self.crps_loss(logits, targets)
        return nll

    @torch.no_grad()
    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        """Posterior predictive mean E[Y] from bucket probabilities."""
        probs = F.softmax(logits, dim=-1)
        centers = self.centers.to(dtype=probs.dtype)
        return (probs * centers).sum(dim=-1)

    @torch.no_grad()
    def quantile(self, logits: torch.Tensor, q: float) -> torch.Tensor:
        """Exact piecewise-linear inverse CDF quantile q in (0, 1)."""
        if not (0.0 < q < 1.0):
            raise ValueError(f"Quantile q must be in (0, 1), got {q}")
        orig_shape = logits.shape[:-1]
        probs = F.softmax(logits.reshape(-1, self.num_buckets), dim=-1)
        cdf = torch.cumsum(probs, dim=-1)  # [N, K]
        cdf_prev = torch.cat([torch.zeros_like(cdf[:, :1]), cdf[:, :-1]], dim=-1)

        idx = torch.searchsorted(cdf.contiguous(), torch.full((cdf.shape[0], 1), q, device=cdf.device, dtype=cdf.dtype))
        idx = idx.clamp(0, self.num_buckets - 1)

        c_hi = torch.gather(cdf, 1, idx).squeeze(1)
        c_lo = torch.gather(cdf_prev, 1, idx).squeeze(1)
        p_b = (c_hi - c_lo).clamp(min=1e-8)
        frac = ((q - c_lo) / p_b).clamp(0.0, 1.0)

        left = self.borders[idx.squeeze(1)].to(dtype=probs.dtype)
        right = self.borders[idx.squeeze(1) + 1].to(dtype=probs.dtype)
        val = left + frac * (right - left)
        return val.view(orig_shape)

    @torch.no_grad()
    def credible_interval(self, logits: torch.Tensor, level: float = 0.90) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (lower, upper) central credible interval for given coverage level."""
        alpha = 0.5 * (1.0 - level)
        return self.quantile(logits, alpha), self.quantile(logits, 1.0 - alpha)
