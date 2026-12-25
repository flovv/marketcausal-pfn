"""Tier 1 Evaluation: Biased-context causal recovery on real RCT datasets (Hillstrom / Criteo)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RCTBiasSplit:
    """Confounded observational context + untouched RCT holdout."""

    obs_indices: np.ndarray
    holdout_indices: np.ndarray
    true_ate: float
    naive_obs_diff: float


def create_confounded_rct_split(
    treatment: np.ndarray,
    outcome: np.ndarray,
    propensity_score_feature: np.ndarray,
    high_propensity_treat_prob: float = 0.85,
    low_propensity_treat_prob: float = 0.15,
    holdout_frac: float = 0.30,
    seed: int = 42,
) -> RCTBiasSplit:
    """Inject realistic selection bias (85/15) into an RCT while keeping an untouched holdout."""
    rng = np.random.default_rng(seed)
    t = np.asarray(treatment, dtype=int)
    y = np.asarray(outcome, dtype=float)
    z = np.asarray(propensity_score_feature, dtype=float)

    n = len(t)
    perm = rng.permutation(n)
    n_holdout = max(1, int(round(n * holdout_frac)))
    holdout_idx = perm[:n_holdout]
    pool_idx = perm[n_holdout:]

    # Ground-truth RCT ATE from untouched holdout
    h_t, h_y = t[holdout_idx], y[holdout_idx]
    true_ate = float(h_y[h_t == 1].mean() - h_y[h_t == 0].mean())

    # Subsample observational pool to create selection bias on `propensity_score_feature`
    med_z = float(np.median(z[pool_idx]))
    is_high = z[pool_idx] > med_z
    is_treated = t[pool_idx] == 1

    keep_prob = np.where(
        is_high,
        np.where(is_treated, high_propensity_treat_prob, 1.0 - high_propensity_treat_prob),
        np.where(is_treated, low_propensity_treat_prob, 1.0 - low_propensity_treat_prob),
    )
    obs_mask = rng.random(len(pool_idx)) < keep_prob
    obs_idx = pool_idx[obs_mask]

    o_t, o_y = t[obs_idx], y[obs_idx]
    naive_diff = float(o_y[o_t == 1].mean() - o_y[o_t == 0].mean())

    return RCTBiasSplit(
        obs_indices=obs_idx,
        holdout_indices=holdout_idx,
        true_ate=true_ate,
        naive_obs_diff=naive_diff,
    )


def ate_relative_error(pred_ate: float, true_ate: float, eps: float = 1e-6) -> float:
    """|hat_tau - tau| / |tau|."""
    return float(abs(pred_ate - true_ate) / max(abs(true_ate), eps))


def empirical_coverage(
    true_values: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
) -> float:
    """Fraction of true causal values falling inside predicted credible intervals."""
    tv = np.asarray(true_values, dtype=float)
    lo = np.asarray(ci_low, dtype=float)
    hi = np.asarray(ci_high, dtype=float)
    return float(np.mean((tv >= lo) & (tv <= hi)))


def compute_qini_score(
    treatment: np.ndarray,
    outcome: np.ndarray,
    uplift_pred: np.ndarray,
) -> float:
    """Compute normalized Qini area under the uplift curve (no external deps)."""
    t = np.asarray(treatment, dtype=int)
    y = np.asarray(outcome, dtype=float)
    score = np.asarray(uplift_pred, dtype=float)

    order = np.argsort(-score)
    t_s = t[order]
    y_s = y[order]

    cum_t = np.cumsum(t_s)
    cum_c = np.cumsum(1 - t_s)
    cum_yt = np.cumsum(y_s * t_s)
    cum_yc = np.cumsum(y_s * (1 - t_s))

    # Avoid division by zero at prefix
    ratio = np.divide(cum_t, np.maximum(cum_c, 1.0))
    qini_curve = cum_yt - cum_yc * ratio
    random_line = np.linspace(0.0, qini_curve[-1], len(qini_curve))
    return float(np.trapezoid(qini_curve - random_line) / max(len(qini_curve), 1))
