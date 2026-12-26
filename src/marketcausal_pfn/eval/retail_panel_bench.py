"""Tier 2 Evaluation: Real weekly retail panel transfer & cross-store DiD lift alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DiDLiftResult:
    """Difference-in-Differences estimate for a store-level promo event."""

    lift_per_week: float
    total_lift: float
    standard_error: float
    pre_parallel_trend_diff: float


def compute_did_lift(
    treated_series: np.ndarray,
    control_series: np.ndarray,
    event_start: int,
    event_end: int,
    pre_window: int = 8,
) -> DiDLiftResult:
    """Compute cross-store Difference-in-Differences causal lift benchmark."""
    y_t = np.asarray(treated_series, dtype=float)
    y_c = np.asarray(control_series, dtype=float)
    pre_start = max(0, event_start - pre_window)

    pre_diff = y_t[pre_start:event_start] - y_c[pre_start:event_start]
    post_diff = y_t[event_start:event_end] - y_c[event_start:event_end]

    pre_mean = float(np.mean(pre_diff))
    post_mean = float(np.mean(post_diff))
    lift_per_week = post_mean - pre_mean
    win_len = max(1, event_end - event_start)
    total_lift = lift_per_week * win_len

    # Welch-style SE of difference in means
    var_pre = float(np.var(pre_diff, ddof=1)) / max(len(pre_diff), 1) if len(pre_diff) > 1 else 0.0
    var_post = float(np.var(post_diff, ddof=1)) / max(len(post_diff), 1) if len(post_diff) > 1 else 0.0
    se = float(np.sqrt(max(var_pre + var_post, 1e-8))) * win_len

    # Check parallel trends via slope difference in pre-period
    if len(pre_diff) >= 3:
        x = np.arange(len(pre_diff), dtype=float)
        slope = float(np.polyfit(x, pre_diff, 1)[0])
    else:
        slope = 0.0

    return DiDLiftResult(
        lift_per_week=lift_per_week,
        total_lift=total_lift,
        standard_error=se,
        pre_parallel_trend_diff=slope,
    )


def evaluate_promo_alignment(
    predicted_lifts: np.ndarray,
    did_lifts: np.ndarray,
) -> dict[str, float]:
    """Compute acceptance gate metrics: Pearson correlation r and sign agreement."""
    p = np.asarray(predicted_lifts, dtype=float)
    d = np.asarray(did_lifts, dtype=float)
    if p.size == 0 or d.size == 0:
        return {"pearson_r": 0.0, "sign_agreement": 0.0, "mae": 0.0}
    if p.size < 2 or np.std(p) < 1e-8 or np.std(d) < 1e-8:
        corr = 0.0
    else:
        corr = float(np.corrcoef(p, d)[0, 1])
    sign_agree = float(np.mean(np.sign(p) == np.sign(d)))
    mae = float(np.mean(np.abs(p - d)))
    return {
        "pearson_r": corr,
        "sign_agreement": sign_agree,
        "mae": mae,
    }
