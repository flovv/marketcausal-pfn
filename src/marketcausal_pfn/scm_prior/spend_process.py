"""Realistic endogenous, pulsing, and collinear marketing spend processes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig


@dataclass
class SpendOutput:
    """Generated media spend matrix and metadata."""

    spend: np.ndarray  # [T, C] non-negative media spend
    is_pulsing: np.ndarray  # [C] bool indicator for offline flighting archetype
    endogeneity: np.ndarray  # [C] correlation strength with latent demand U_t


def _sample_semi_markov_mask(
    rng: np.random.Generator,
    num_steps: int,
    p_zero: float,
) -> np.ndarray:
    """Sample a clustered on/off flighting mask mimicking TV/OOH/Audio bursts."""
    mask = np.zeros(num_steps, dtype=np.float32)
    on_prob = 1.0 - p_zero
    # Mean burst duration between 2 and 6 weeks
    mean_on = float(rng.uniform(2.0, 6.0))
    mean_off = max(1.0, mean_on * (1.0 - on_prob) / max(on_prob, 1e-3))
    p_on_to_off = min(0.95, 1.0 / mean_on)
    p_off_to_on = min(0.95, 1.0 / mean_off)

    state = 1 if rng.random() < on_prob else 0
    for t in range(num_steps):
        mask[t] = float(state)
        if state == 1 and rng.random() < p_on_to_off:
            state = 0
        elif state == 0 and rng.random() < p_off_to_on:
            state = 1

    # Guarantee at least one active flight so channel scale is well-defined
    if mask.sum() == 0:
        start = int(rng.integers(0, max(1, num_steps - 2)))
        mask[start : min(num_steps, start + 3)] = 1.0
    return mask


def _sample_corr_cholesky(
    rng: np.random.Generator,
    num_channels: int,
    strength: float,
) -> np.ndarray:
    """Build a valid Cholesky factor for cross-channel campaign collinearity."""
    if num_channels == 1 or strength <= 0.0:
        return np.eye(num_channels, dtype=np.float32)

    # Single dominant campaign factor + idiosyncratic jitter ensures PSD
    root_s = float(np.sqrt(min(strength, 0.99)))
    loading = rng.uniform(0.45 * root_s, root_s, size=(num_channels, 1)).astype(np.float32)
    # Randomly flip signs occasionally for opposing budget shifts
    signs = rng.choice([-1.0, 1.0], size=(num_channels, 1), p=[0.1, 0.9]).astype(np.float32)
    loading *= signs
    cov = loading @ loading.T
    diag_add = np.maximum(1.0 - np.diag(cov), 1e-3)
    cov += np.diag(diag_add)
    return np.linalg.cholesky(cov).astype(np.float32)


def generate_spend(
    rng: np.random.Generator,
    num_steps: int,
    num_channels: int,
    latent_demand: np.ndarray,
    cfg: PriorConfig,
) -> SpendOutput:
    """Generate correlated, optionally pulsing and endogenous media spend series."""
    chol = _sample_corr_cholesky(rng, num_channels, cfg.cross_channel_corr_strength)

    # Shared correlated innovations -> AR(1) latent spend log-drivers
    z_indep = rng.normal(0.0, 1.0, size=(num_steps, num_channels)).astype(np.float32)
    z_corr = z_indep @ chol.T

    spend = np.zeros((num_steps, num_channels), dtype=np.float32)
    is_pulsing = np.zeros(num_channels, dtype=bool)
    endogeneity = np.zeros(num_channels, dtype=np.float32)

    for k in range(num_channels):
        phi = float(rng.uniform(0.35, 0.85))
        driver = np.zeros(num_steps, dtype=np.float32)
        scale_innov = float(np.sqrt(max(1.0 - phi**2, 1e-3)))
        driver[0] = z_corr[0, k]
        for t in range(1, num_steps):
            driver[t] = phi * driver[t - 1] + scale_innov * z_corr[t, k]

        if cfg.endogeneity_enabled:
            rho = float(rng.beta(cfg.endogeneity_alpha, cfg.endogeneity_beta))
        else:
            rho = 0.0
        endogeneity[k] = rho

        # Mix contemporaneous, forward-looking (pre-holiday booking), or lagged (ROAS feedback) demand
        conf_sig = latent_demand
        if cfg.endogeneity_enabled and rho > 0.0:
            if cfg.lead_confound_prob > 0.0 and rng.random() < cfg.lead_confound_prob:
                lead = int(rng.integers(1, 4))
                lead_sig = np.roll(latent_demand, -lead)
                lead_sig[-lead:] = latent_demand[-1]
                conf_sig = 0.5 * conf_sig + 0.5 * lead_sig
            if cfg.feedback_prob > 0.0 and rng.random() < cfg.feedback_prob:
                lag = int(rng.integers(1, 3))
                lag_sig = np.roll(latent_demand, lag)
                lag_sig[:lag] = latent_demand[0]
                conf_sig = 0.5 * conf_sig + 0.5 * lag_sig
            conf_std = float(np.std(conf_sig))
            if conf_std > cfg.eps:
                conf_sig = (conf_sig - np.mean(conf_sig)) / conf_std

        log_spend = np.sqrt(max(1.0 - rho**2, 0.05)) * driver + rho * conf_sig
        vol = float(rng.uniform(0.35, 0.9))
        level = float(np.exp(rng.uniform(0.5, 2.5)))  # varied raw brand budgets
        raw_s = level * np.exp(np.clip(vol * log_spend, -3.5, 3.5))

        if cfg.binary_promo_channel_prob > 0.0 and rng.random() < cfg.binary_promo_channel_prob:
            is_pulsing[k] = True
            p_zero = float(rng.uniform(max(0.50, cfg.zero_inflation_min), min(0.92, cfg.zero_inflation_max + 0.12)))
            raw_s = _sample_semi_markov_mask(rng, num_steps, p_zero)
        elif rng.random() < cfg.pulsing_channel_prob:
            is_pulsing[k] = True
            p_zero = float(rng.uniform(cfg.zero_inflation_min, cfg.zero_inflation_max))
            mask = _sample_semi_markov_mask(rng, num_steps, p_zero)
            # Boost active flights so pulsing channels carry comparable signal
            raw_s *= mask * float(rng.uniform(1.0, 2.2))

        spend[:, k] = raw_s.astype(np.float32)

    return SpendOutput(
        spend=spend,
        is_pulsing=is_pulsing,
        endogeneity=endogeneity,
    )
