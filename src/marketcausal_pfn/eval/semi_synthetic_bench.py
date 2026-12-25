"""Tier 3 Evaluation: Real baseline series + injected ground-truth media response."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.interventions import exact_do_lift
from marketcausal_pfn.scm_prior.spend_process import generate_spend
from marketcausal_pfn.scm_prior.transforms import (
    ResponseParams,
    compute_media_contribution,
    sample_response_params,
)


@dataclass
class SemiSyntheticCase:
    """Real baseline series augmented with known ground-truth adstock + Hill media lift."""

    y_obs: np.ndarray  # [T] real baseline + injected media
    real_baseline: np.ndarray  # [T] untouched real baseline
    spend: np.ndarray  # [T, C]
    response: ResponseParams
    factual_media_total: np.ndarray  # [T]
    endogenous_channel_idx: int


def build_semi_synthetic_case(
    real_baseline: np.ndarray,
    num_channels: int = 4,
    horizon_weeks: int | None = None,
    seed: int = 42,
    cfg: PriorConfig | None = None,
) -> SemiSyntheticCase:
    """Overlay realistic multi-channel media (with 1 endogenous channel) on real baseline sales."""
    rng = np.random.default_rng(seed)
    base = np.asarray(real_baseline, dtype=np.float32)
    if horizon_weeks is not None:
        base = base[:horizon_weeks]
    t = len(base)

    # Standardize real baseline to serve as the latent demand confounder for 1 channel
    u_real = (base - np.mean(base)) / (np.std(base) + 1e-6)
    prior_cfg = cfg or PriorConfig(endogeneity_enabled=True)
    spend_out = generate_spend(rng, t, num_channels, u_real, prior_cfg)

    baseline_med = float(np.median(np.maximum(base, 1e-6)))
    response = sample_response_params(rng, spend_out.spend, baseline_med, prior_cfg)
    _, media_total = compute_media_contribution(spend_out.spend, response)
    y_obs = np.maximum(base + media_total, 0.0).astype(np.float32)

    endo_idx = int(np.argmax(spend_out.endogeneity))
    return SemiSyntheticCase(
        y_obs=y_obs,
        real_baseline=base,
        spend=spend_out.spend,
        response=response,
        factual_media_total=media_total,
        endogenous_channel_idx=endo_idx,
    )


def iroas_mape(
    pred_lifts: np.ndarray,
    true_lifts: np.ndarray,
    delta_spend: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Incremental ROAS MAPE across evaluation queries."""
    pred_iroas = np.asarray(pred_lifts, dtype=float) / np.maximum(np.abs(delta_spend), eps)
    true_iroas = np.asarray(true_lifts, dtype=float) / np.maximum(np.abs(delta_spend), eps)
    return float(np.mean(np.abs(pred_iroas - true_iroas) / np.maximum(np.abs(true_iroas), eps)))


def true_case_lift(
    case: SemiSyntheticCase,
    channel_idx: int,
    t_start: int,
    t_end: int,
    multiplier: float,
) -> float:
    """Return exact ground-truth incremental lift for a semi-synthetic case query."""
    return exact_do_lift(
        spend=case.spend,
        response=case.response,
        factual_media_total=case.factual_media_total,
        channel_idx=channel_idx,
        t_start=t_start,
        t_end=t_end,
        multiplier=multiplier,
    )
