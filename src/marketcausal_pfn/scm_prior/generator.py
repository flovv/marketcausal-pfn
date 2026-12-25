"""Vectorized episode sampler and scale-invariant batch generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from marketcausal_pfn.scm_prior.baseline import generate_baseline
from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.interventions import sample_queries_and_anchors
from marketcausal_pfn.scm_prior.spend_process import generate_spend
from marketcausal_pfn.scm_prior.transforms import compute_media_contribution, sample_response_params

# Variable role vocabulary matching the neural architecture
ROLE_PAD = 0
ROLE_TARGET = 1
ROLE_MEDIA = 2
ROLE_CONTROL = 3
ROLE_PRICE = 4


@dataclass
class EpisodeBatch:
    """Padded PyTorch batch of synthetic marketing SCM episodes."""

    x_obs: torch.Tensor  # [B, T_max, V_max] normalized observational panel
    x_mask: torch.Tensor  # [B, T_max, V_max] bool (True where observed & valid)
    t_mask: torch.Tensor  # [B, T_max] bool (True where time step valid)
    v_type: torch.Tensor  # [B, V_max] long role ids {PAD, TARGET, MEDIA, CONTROL, PRICE}
    anchors: torch.Tensor  # [B, N_anc, 5] (var_idx, t_start_norm, t_end_norm, lift_hat, lift_se)
    anchor_mask: torch.Tensor  # [B, N_anc] bool (True where anchor valid)
    queries: torch.Tensor  # [B, N_qry, 4] (var_idx, t_start_norm, t_end_norm, multiplier)
    targets: torch.Tensor  # [B, N_qry] normalized exact counterfactual lift Delta Y*
    y_iqr: torch.Tensor  # [B] robust scale factor to unnormalize predictions back to raw units

    def to(self, device: torch.device | str) -> EpisodeBatch:
        return EpisodeBatch(
            x_obs=self.x_obs.to(device, non_blocking=True),
            x_mask=self.x_mask.to(device, non_blocking=True),
            t_mask=self.t_mask.to(device, non_blocking=True),
            v_type=self.v_type.to(device, non_blocking=True),
            anchors=self.anchors.to(device, non_blocking=True),
            anchor_mask=self.anchor_mask.to(device, non_blocking=True),
            queries=self.queries.to(device, non_blocking=True),
            targets=self.targets.to(device, non_blocking=True),
            y_iqr=self.y_iqr.to(device, non_blocking=True),
        )


def robust_target_stats(y: np.ndarray, eps: float = 1e-6) -> tuple[float, float]:
    """Compute pre-period/full robust median and IQR for scale-invariant normalization."""
    med = float(np.median(y))
    q75, q25 = np.percentile(y, [75, 25])
    iqr = float(q75 - q25)
    if iqr < eps:
        iqr = float(np.std(y))
    if iqr < eps:
        iqr = max(abs(med) * 0.1, 1.0)
    return med, iqr


def normalize_spend_channel(s: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, float]:
    """Normalize a spend channel by its non-zero 90th percentile into [0, ~2]."""
    nz = s[s > eps]
    scale = float(np.percentile(nz, 90)) if nz.size > 0 else 1.0
    scale = max(scale, eps)
    return np.clip(s / scale, 0.0, 5.0).astype(np.float32), scale


class SyntheticSCMGenerator:
    """On-the-fly infinite stream generator of synthetic marketing SCM episodes."""

    def __init__(self, cfg: PriorConfig, seed: int | None = None) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def set_config(self, cfg: PriorConfig) -> None:
        self.cfg = cfg

    def sample_episode(
        self,
        num_steps: int | None = None,
        num_channels: int | None = None,
        num_controls: int | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Sample a single complete synthetic brand world with exact do-targets."""
        cfg = self.cfg
        t = (
            int(self.rng.integers(cfg.time_steps_min, cfg.time_steps_max + 1))
            if num_steps is None
            else int(num_steps)
        )
        c = (
            int(self.rng.integers(cfg.num_channels_min, cfg.num_channels_max + 1))
            if num_channels is None
            else int(num_channels)
        )
        m = (
            int(self.rng.integers(cfg.num_controls_min, cfg.num_controls_max + 1))
            if num_controls is None
            else int(num_controls)
        )

        base = generate_baseline(self.rng, t, m, cfg)
        spend_out = generate_spend(self.rng, t, c, base.latent_demand, cfg)
        baseline_med = float(np.median(base.baseline))
        response = sample_response_params(self.rng, spend_out.spend, baseline_med, cfg)
        _, media_total = compute_media_contribution(spend_out.spend, response)

        y_raw = np.maximum(base.baseline + base.control_effects + media_total + base.noise, 0.0)
        y_med, y_iqr = robust_target_stats(y_raw, cfg.eps)
        y_norm = np.clip((y_raw - y_med) / y_iqr, -10.0, 10.0).astype(np.float32)

        # Normalize spend channels and controls
        v_total = 1 + c + m
        x_obs = np.zeros((t, v_total), dtype=np.float32)
        v_type = np.zeros(v_total, dtype=np.int64)

        x_obs[:, 0] = y_norm
        v_type[0] = ROLE_TARGET
        for k in range(c):
            s_norm, _ = normalize_spend_channel(spend_out.spend[:, k], cfg.eps)
            x_obs[:, 1 + k] = s_norm
            v_type[1 + k] = ROLE_MEDIA
        for j in range(m):
            x_obs[:, 1 + c + j] = np.clip(base.controls[:, j], -6.0, 6.0)
            v_type[1 + c + j] = ROLE_CONTROL

        interventions = sample_queries_and_anchors(
            rng=self.rng,
            spend=spend_out.spend,
            response=response,
            factual_media_total=media_total,
            y_iqr=y_iqr,
            cfg=cfg,
        )

        # Shift channel_idx (0..C-1) -> variable column idx (1..C) since col 0 is TARGET
        queries = interventions.queries.copy()
        queries[:, 0] += 1.0
        anchors = interventions.anchors.copy()
        anchors[interventions.anchor_mask, 0] += 1.0

        return {
            "x_obs": x_obs,
            "v_type": v_type,
            "anchors": anchors,
            "anchor_mask": interventions.anchor_mask,
            "queries": queries,
            "targets": interventions.targets,
            "y_iqr": float(y_iqr),
        }

    def sample_batch(self, batch_size: int) -> EpisodeBatch:
        """Sample a padded PyTorch batch of distinct synthetic brands."""
        cfg = self.cfg
        # Share T and variable caps within a batch for efficient tensor packing
        t_batch = int(self.rng.integers(cfg.time_steps_min, cfg.time_steps_max + 1))
        c_max = int(cfg.num_channels_max)
        m_max = int(cfg.num_controls_max)
        v_max = 1 + c_max + m_max

        x_obs = np.zeros((batch_size, t_batch, v_max), dtype=np.float32)
        x_mask = np.zeros((batch_size, t_batch, v_max), dtype=bool)
        t_mask = np.ones((batch_size, t_batch), dtype=bool)
        v_type = np.zeros((batch_size, v_max), dtype=np.int64)
        anchors = np.zeros((batch_size, cfg.max_anchors, 5), dtype=np.float32)
        anchor_mask = np.zeros((batch_size, cfg.max_anchors), dtype=bool)
        queries = np.zeros((batch_size, cfg.num_queries, 4), dtype=np.float32)
        targets = np.zeros((batch_size, cfg.num_queries), dtype=np.float32)
        y_iqr = np.zeros(batch_size, dtype=np.float32)

        for b in range(batch_size):
            ep = self.sample_episode(num_steps=t_batch)
            ep_x = ep["x_obs"]
            assert isinstance(ep_x, np.ndarray)
            v_ep = ep_x.shape[1]
            x_obs[b, :, :v_ep] = ep_x
            x_mask[b, :, :v_ep] = True
            v_type[b, :v_ep] = ep["v_type"]
            anchors[b] = ep["anchors"]
            anchor_mask[b] = ep["anchor_mask"]
            queries[b] = ep["queries"]
            targets[b] = ep["targets"]
            y_iqr[b] = float(ep["y_iqr"])

        return EpisodeBatch(
            x_obs=torch.from_numpy(x_obs),
            x_mask=torch.from_numpy(x_mask),
            t_mask=torch.from_numpy(t_mask),
            v_type=torch.from_numpy(v_type),
            anchors=torch.from_numpy(anchors),
            anchor_mask=torch.from_numpy(anchor_mask),
            queries=torch.from_numpy(queries),
            targets=torch.from_numpy(targets),
            y_iqr=torch.from_numpy(y_iqr),
        )
