"""Vectorized episode sampler and scale-invariant batch generator (v2 prior)."""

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
    anchors: torch.Tensor  # [B, N_anc, 6] (var_idx, t_start_norm, t_end_norm, multiplier, lift_hat, lift_se)
    anchor_mask: torch.Tensor  # [B, N_anc] bool (True where anchor valid)
    queries: torch.Tensor  # [B, N_qry, 4] (var_idx, t_start_norm, t_end_norm, multiplier)
    targets: torch.Tensor  # [B, N_qry] per-week normalized exact counterfactual lift Delta Y*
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

        # Optional observed price covariate with realistic negative demand elasticity
        has_price = bool(cfg.price_channel_prob > 0.0 and self.rng.random() < cfg.price_channel_prob)
        num_price = 1 if has_price else 0

        base = generate_baseline(self.rng, t, m, cfg)
        spend_out = generate_spend(self.rng, t, c, base.latent_demand, cfg)
        baseline_med = float(np.median(base.baseline))
        response = sample_response_params(self.rng, spend_out.spend, baseline_med, cfg)
        activations, media_total = compute_media_contribution(spend_out.spend, response)

        # v5 Twin-channel collinearity stress: near-identical spend (rho in [0.88, 0.99])
        # paired with an anti-correlated U-shaped Beta(0.5, 0.5) split of combined beta_t.
        # Under observational equivalence, Bayes-optimal posteriors MUST widen CI90 unless anchored.
        twin_chs: set[int] = set()
        if c >= 2 and cfg.collinear_twin_prob > 0.0 and self.rng.random() < cfg.collinear_twin_prob:
            ch_a, ch_b = (int(x) for x in self.rng.choice(c, size=2, replace=False))
            s_a = spend_out.spend[:, ch_a]
            s_b = spend_out.spend[:, ch_b]
            std_a = float(np.std(s_a))
            std_b = float(np.std(s_b))
            if std_a > cfg.eps and std_b > cfg.eps:
                rho_twin = float(self.rng.uniform(cfg.collinear_twin_rho_min, cfg.collinear_twin_rho_max))
                z_a = (s_a - float(np.mean(s_a))) / std_a
                z_b = (s_b - float(np.mean(s_b))) / std_b
                z_mix = rho_twin * z_a + float(np.sqrt(max(1.0 - rho_twin**2, 1e-4))) * z_b
                s_b_new = np.maximum(float(np.mean(s_b)) + std_b * z_mix, 0.0).astype(np.float32)
                if float(np.sum(s_b_new)) > cfg.eps:
                    spend_out.spend[:, ch_b] = s_b_new
                    nz_b = s_b_new[s_b_new > cfg.eps]
                    response.channels[ch_b].spend_scale = float(max(np.percentile(nz_b, 90), cfg.eps)) if nz_b.size else 1.0
                    # Re-split combined effectiveness with U-shaped Beta(0.5, 0.5)
                    beta_sum = response.channels[ch_a].beta_t + response.channels[ch_b].beta_t
                    if float(np.max(beta_sum)) <= cfg.eps:
                        beta_sum = np.full(t, float(baseline_med * 0.25), dtype=np.float32)
                    w_split = float(self.rng.beta(0.5, 0.5))
                    response.channels[ch_a].beta_t = (w_split * beta_sum).astype(np.float32)
                    response.channels[ch_b].beta_t = ((1.0 - w_split) * beta_sum).astype(np.float32)
                    twin_chs = {ch_a, ch_b}
                    activations, media_total = compute_media_contribution(spend_out.spend, response)

        # Optional Brand-Search demand-harvesting mediator archetype:
        # High correlation with Sales (via U_t + upper-funnel mediation), near-zero true incrementality.
        if c >= 2 and cfg.brand_search_mediator_prob > 0.0 and self.rng.random() < cfg.brand_search_mediator_prob:
            brand_pool = [k for k in range(c) if k not in twin_chs] or list(range(c))
            brand_ch = int(self.rng.choice(brand_pool))
            candidates = [k for k in range(c) if k != brand_ch]
            pulsing_cands = [k for k in candidates if spend_out.is_pulsing[k]]
            pool = pulsing_cands if pulsing_cands else candidates
            n_up = min(len(pool), int(self.rng.integers(1, 3)))
            upper_chs = self.rng.choice(pool, size=n_up, replace=False)

            upper_sig = np.mean(activations[:, upper_chs], axis=1).astype(np.float32)
            u_std = float(np.std(upper_sig))
            if u_std > cfg.eps:
                upper_sig = (upper_sig - float(np.mean(upper_sig))) / u_std

            # Real Brand Search harvests TOTAL realized demand (seasonality, holidays, trend, breaks, PR/TV buzz)
            total_demand_raw = np.log(np.maximum(base.baseline + media_total, cfg.eps)).astype(np.float32)
            td_std = float(np.std(total_demand_raw))
            total_demand = (total_demand_raw - float(np.mean(total_demand_raw))) / (td_std + cfg.eps)

            rho_u = float(self.rng.uniform(cfg.brand_search_demand_rho_min, cfg.brand_search_demand_rho_max))
            gamma_m = float(self.rng.uniform(0.35, 1.0) * cfg.brand_search_mediation_strength)
            noise_b = self.rng.normal(0.0, 1.0, size=t).astype(np.float32)
            resid_w = float(np.sqrt(max(1.0 - min(rho_u**2, 0.95), 0.05)))
            driver_b = rho_u * total_demand + gamma_m * upper_sig + resid_w * noise_b
            vol_b = float(self.rng.uniform(0.35, 0.70))
            level_b = float(np.exp(self.rng.uniform(0.8, 2.5)))
            spend_out.spend[:, brand_ch] = (level_b * np.exp(np.clip(vol_b * driver_b, -3.5, 3.5))).astype(np.float32)

            # Re-normalize brand channel spend scale and set spike-and-slab low/zero beta_t
            nz_b = spend_out.spend[:, brand_ch][spend_out.spend[:, brand_ch] > cfg.eps]
            response.channels[brand_ch].spend_scale = float(max(np.percentile(nz_b, 90), cfg.eps)) if nz_b.size else 1.0
            if self.rng.random() < cfg.brand_search_zero_beta_prob:
                response.channels[brand_ch].beta_t[:] = 0.0
            else:
                tiny_beta = float(baseline_med * self.rng.uniform(0.01, 0.08))
                response.channels[brand_ch].beta_t[:] = tiny_beta

            # Recompute factual activations & media_total with the mediated Brand-Search spend
            activations, media_total = compute_media_contribution(spend_out.spend, response)

        price_effect = np.zeros(t, dtype=np.float32)
        price_norm = np.zeros(t, dtype=np.float32)
        if has_price:
            # Standardized log-price series with occasional temporary promo discounts
            p_raw = self.rng.normal(0.0, 0.08, size=t).astype(np.float32)
            promo_mask = self.rng.random(t) < 0.20
            p_raw[promo_mask] -= self.rng.uniform(0.10, 0.35, size=int(promo_mask.sum())).astype(np.float32)
            p_std = float(np.std(p_raw)) + cfg.eps
            price_norm = np.clip((p_raw - float(np.mean(p_raw))) / p_std, -6.0, 6.0).astype(np.float32)
            # Negative price elasticity (higher price -> lower sales)
            elast = -float(self.rng.uniform(0.05, 0.30)) * baseline_med
            price_effect = elast * price_norm

        y_latent = base.baseline + base.control_effects + price_effect + media_total + base.noise
        target_jacobian = 1.0
        if cfg.bounded_target:
            latent_center = float(np.median(y_latent))
            latent_scale = max(float(np.std(y_latent)) * 1.5, cfg.eps)
            logit_offset = float(self.rng.uniform(-1.4, 1.4))  # ~20% to ~80% baseline awareness
            z = np.clip((y_latent - latent_center) / latent_scale + logit_offset, -12.0, 12.0)
            p_raw = 1.0 / (1.0 + np.exp(-z))
            y_raw = (100.0 * p_raw).astype(np.float32)
            # Local dY/d(latent) converts latent do-lift into bounded [0, 100] percentage-point units
            target_jacobian = float(np.mean(100.0 * p_raw * (1.0 - p_raw)) / latent_scale)
        else:
            y_raw = np.maximum(y_latent, 0.0).astype(np.float32)

        y_obs_series = y_raw
        if cfg.rolling_smooth_window > 1:
            w = int(cfg.rolling_smooth_window)
            kernel = np.ones(w, dtype=np.float32) / float(w)
            padded = np.pad(y_raw, (w - 1, 0), mode="edge")
            y_obs_series = np.convolve(padded, kernel, mode="valid").astype(np.float32)

        y_med, y_iqr = robust_target_stats(y_obs_series, cfg.eps)
        y_norm = np.clip((y_obs_series - y_med) / y_iqr, -10.0, 10.0).astype(np.float32)

        v_total = 1 + c + m + num_price
        x_obs = np.zeros((t, v_total), dtype=np.float32)
        x_mask = np.ones((t, v_total), dtype=bool)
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
        if has_price:
            x_obs[:, 1 + c + m] = price_norm
            v_type[1 + c + m] = ROLE_PRICE

        # Randomly mask a small fraction of cells so CellInputEncoder learns missingness semantics
        if cfg.missing_cell_prob > 0.0:
            drop = self.rng.random((t, v_total)) < cfg.missing_cell_prob
            x_mask[drop] = False
            x_obs[drop] = 0.0

        # Extra target-only missingness for sparse/monthly Brand KPI survey trackers
        if cfg.target_missing_prob > 0.0:
            drop_y = self.rng.random(t) < cfg.target_missing_prob
            if drop_y.all():
                drop_y[0] = False
            x_mask[drop_y, 0] = False
            x_obs[drop_y, 0] = 0.0

        interventions = sample_queries_and_anchors(
            rng=self.rng,
            spend=spend_out.spend,
            response=response,
            factual_media_total=media_total,
            y_iqr=y_iqr / max(target_jacobian, cfg.eps),
            cfg=cfg,
            factual_activations=activations,
        )

        # Shift channel_idx (0..C-1) -> variable column idx (1..C) since col 0 is TARGET
        queries = interventions.queries.copy()
        queries[:, 0] += 1.0
        anchors = interventions.anchors.copy()
        anchors[interventions.anchor_mask, 0] += 1.0

        return {
            "x_obs": x_obs,
            "x_mask": x_mask,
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
        t_batch = int(self.rng.integers(cfg.time_steps_min, cfg.time_steps_max + 1))
        c_max = int(cfg.num_channels_max)
        m_max = int(cfg.num_controls_max)
        p_max = 1 if cfg.price_channel_prob > 0.0 else 0
        v_max = 1 + c_max + m_max + p_max

        x_obs = np.zeros((batch_size, t_batch, v_max), dtype=np.float32)
        x_mask = np.zeros((batch_size, t_batch, v_max), dtype=bool)
        t_mask = np.ones((batch_size, t_batch), dtype=bool)
        v_type = np.zeros((batch_size, v_max), dtype=np.int64)
        anchors = np.zeros((batch_size, cfg.max_anchors, 6), dtype=np.float32)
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
            x_mask[b, :, :v_ep] = ep["x_mask"]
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
