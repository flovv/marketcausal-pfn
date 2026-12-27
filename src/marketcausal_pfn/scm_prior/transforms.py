"""Structural media response transforms: adstock, saturation, TVP drift, and synergy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig


@dataclass
class ChannelParams:
    """Sampled structural parameters for a single media channel."""

    adstock_type: str  # "geometric" or "weibull"
    adstock_weights: np.ndarray  # [max_lag] normalized to sum to 1
    saturation_type: str  # "hill" or "logistic"
    sat_param_1: float  # K (half-sat) for Hill, lambda for Logistic
    sat_param_2: float  # slope s for Hill, unused (0.0) for Logistic
    beta_t: np.ndarray  # [T] time-varying effectiveness multiplier
    spend_scale: float  # non-zero 90th percentile used to normalize spend before saturation


@dataclass
class ResponseParams:
    """Full structural response specification for an episode."""

    channels: list[ChannelParams]
    synergy_pairs: list[tuple[int, int, float]]  # (ch_i, ch_j, eta_ij)
    max_lag: int


def _geometric_weights(decay: float, max_lag: int) -> np.ndarray:
    lags = np.arange(max_lag, dtype=np.float32)
    w = np.power(decay, lags)
    return (w / np.sum(w)).astype(np.float32)


def _weibull_weights(shape: float, scale: float, max_lag: int) -> np.ndarray:
    """Discrete Weibull PDF carryover weights allowing delayed peak response."""
    lags = np.arange(1, max_lag + 1, dtype=np.float32)
    x = lags / max(scale, 1e-3)
    w = (shape / max(scale, 1e-3)) * np.power(x, shape - 1.0) * np.exp(-np.power(x, shape))
    s = float(np.sum(w))
    if not np.isfinite(s) or s <= 1e-8:
        return _geometric_weights(0.4, max_lag)
    return (w / s).astype(np.float32)


def apply_adstock(series: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply causal 1D adstock convolution preserving length T."""
    full = np.convolve(series.astype(np.float32), weights.astype(np.float32), mode="full")
    return full[: len(series)].astype(np.float32)


def apply_saturation(x: np.ndarray, params: ChannelParams) -> np.ndarray:
    """Apply Hill (concave or S-shaped) or Logistic saturation on scaled adstocked spend."""
    x_pos = np.maximum(x / max(params.spend_scale, 1e-6), 0.0)
    if params.saturation_type == "hill":
        k_half = max(params.sat_param_1, 1e-4)
        slope = max(params.sat_param_2, 0.2)
        xs = np.power(x_pos, slope)
        ks = k_half**slope
        return (xs / (xs + ks + 1e-8)).astype(np.float32)
    # Logistic saturation: (1 - exp(-lam * x)) / (1 + exp(-lam * x))
    lam = max(params.sat_param_1, 1e-3)
    e = np.exp(-np.clip(lam * x_pos, 0.0, 40.0))
    return ((1.0 - e) / (1.0 + e)).astype(np.float32)


def _nonzero_p90(series: np.ndarray, eps: float = 1e-6) -> float:
    nz = series[series > eps]
    if nz.size == 0:
        return 1.0
    return float(max(np.percentile(nz, 90), eps))


def sample_response_params(
    rng: np.random.Generator,
    spend: np.ndarray,
    baseline_median: float,
    cfg: PriorConfig,
) -> ResponseParams:
    """Sample diverse adstock, saturation, TVP drift, and synergy parameters."""
    num_steps, num_channels = spend.shape
    channels: list[ChannelParams] = []

    # Target total media share of baseline sales between 10% and 55%
    target_total_share = float(rng.uniform(0.10, 0.55))
    is_null = np.zeros(num_channels, dtype=bool)
    if cfg.null_channel_prob > 0.0 and num_channels >= 2:
        is_null = rng.random(num_channels) < cfg.null_channel_prob
        if is_null.all():
            is_null[int(rng.integers(0, num_channels))] = False
    active_count = int((~is_null).sum())
    active_weights = rng.dirichlet(np.ones(active_count)).astype(np.float32)
    raw_weights = np.zeros(num_channels, dtype=np.float32)
    raw_weights[~is_null] = active_weights

    for k in range(num_channels):
        if rng.random() < cfg.weibull_adstock_prob:
            ad_type = "weibull"
            shape = float(rng.uniform(1.1, 3.2))
            scale = float(rng.uniform(1.2, max(2.0, cfg.max_lag * 0.6)))
            weights = _weibull_weights(shape, scale, cfg.max_lag)
        else:
            ad_type = "geometric"
            decay = float(rng.beta(1.5, 3.5))
            weights = _geometric_weights(decay, cfg.max_lag)

        # Optional post-promo stockpiling / pantry-loading dip (negative carryover)
        if not is_null[k] and cfg.pantry_loading_prob > 0.0 and rng.random() < cfg.pantry_loading_prob:
            weights = np.zeros(cfg.max_lag, dtype=np.float32)
            weights[0] = 1.0
            if cfg.max_lag > 1:
                weights[1] = -float(rng.uniform(0.12, 0.35))
            if cfg.max_lag > 2:
                weights[2] = -float(rng.uniform(0.05, 0.15))

        if rng.random() < cfg.logistic_saturation_prob:
            sat_type = "logistic"
            p1 = float(rng.uniform(0.8, 3.5))  # lambda
            p2 = 0.0
        else:
            sat_type = "hill"
            p1 = float(rng.uniform(0.25, 1.3))  # K in normalized units
            # Mix of concave (s <= 1) and S-shaped (s > 1)
            p2 = float(rng.uniform(0.55, 1.0) if rng.random() < 0.65 else rng.uniform(1.0, 2.4))

        beta_base = 0.0 if is_null[k] else float(baseline_median * target_total_share * raw_weights[k] * 2.2)
        if (
            not is_null[k]
            and cfg.retail_promo_spike_prob > 0.0
            and rng.random() < cfg.retail_promo_spike_prob
        ):
            beta_base *= float(rng.uniform(cfg.retail_promo_mult_min, cfg.retail_promo_mult_max))

        # Optional TVP drift (random walk or piecewise regime shift)
        beta_t = np.full(num_steps, beta_base, dtype=np.float32)
        if not is_null[k] and cfg.tvp_drift_prob > 0.0 and rng.random() < cfg.tvp_drift_prob:
            if rng.random() < 0.5:
                rw = np.cumsum(rng.normal(0.0, cfg.tvp_drift_std, size=num_steps)).astype(
                    np.float32
                )
                rw = np.clip(rw, -0.6, 0.6)
                beta_t = (beta_base * (1.0 + rw)).astype(np.float32)
            else:
                low_t = max(1, int(0.25 * num_steps))
                high_t = max(low_t + 1, int(0.8 * num_steps))
                shift_t = int(rng.integers(low_t, high_t))
                mult = float(rng.uniform(0.55, 1.55))
                beta_t[shift_t:] *= mult
        beta_t = np.maximum(beta_t, 0.0)

        channels.append(
            ChannelParams(
                adstock_type=ad_type,
                adstock_weights=weights,
                saturation_type=sat_type,
                sat_param_1=p1,
                sat_param_2=p2,
                beta_t=beta_t,
                spend_scale=_nonzero_p90(spend[:, k], cfg.eps),
            )
        )

    synergy_pairs: list[tuple[int, int, float]] = []
    if num_channels >= 2 and cfg.synergy_prob > 0.0 and rng.random() < cfg.synergy_prob:
        i, j = rng.choice(num_channels, size=2, replace=False)
        eta = float(baseline_median * cfg.synergy_scale * rng.uniform(0.2, 1.0))
        synergy_pairs.append((int(i), int(j), eta))

    return ResponseParams(
        channels=channels,
        synergy_pairs=synergy_pairs,
        max_lag=cfg.max_lag,
    )


def compute_media_contribution(
    spend: np.ndarray,
    response: ResponseParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel saturated activations [T, C] and total media contribution [T]."""
    num_steps, num_channels = spend.shape
    activations = np.zeros((num_steps, num_channels), dtype=np.float32)
    total = np.zeros(num_steps, dtype=np.float32)

    for k in range(num_channels):
        cp = response.channels[k]
        ad = apply_adstock(spend[:, k], cp.adstock_weights)
        sat = apply_saturation(ad, cp)
        activations[:, k] = sat
        total += cp.beta_t * sat

    for i, j, eta in response.synergy_pairs:
        total += eta * activations[:, i] * activations[:, j]

    return activations, total
