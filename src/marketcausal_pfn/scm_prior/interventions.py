"""Exact do()-interventions, active-flight counterfactual queries, and 6-field anchor tokens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.transforms import (
    ResponseParams,
    apply_adstock,
    apply_saturation,
    compute_media_contribution,
)


@dataclass
class InterventionBatch:
    """Queries, exact noise-free counterfactual lifts, and optional experimental anchors."""

    queries: np.ndarray  # [N_qry, 4]: (channel_idx, t_start_norm, t_end_norm, multiplier)
    targets: np.ndarray  # [N_qry]: per-week normalized incremental outcome Delta Y* / (win_len * y_iqr)
    anchors: np.ndarray  # [max_anchors, 6]: (channel_idx, t_start_norm, t_end_norm, multiplier, lift_hat, lift_se)
    anchor_mask: np.ndarray  # [max_anchors]: bool (True where valid anchor exists)


def exact_do_lift(
    spend: np.ndarray,
    response: ResponseParams,
    factual_media_total: np.ndarray,
    channel_idx: int,
    t_start: int,
    t_end: int,
    multiplier: float,
    factual_activations: np.ndarray | None = None,
) -> float:
    """Compute exact noise-free incremental outcome from clamping S_{k, t_start:t_end}.

    When `factual_activations` is supplied, recomputes ONLY the perturbed channel and
    its incident synergy pairs (~5-8x faster than recomputing all C channels).
    """
    num_steps = spend.shape[0]
    t_start = max(0, min(t_start, num_steps - 1))
    t_end = max(t_start + 1, min(t_end, num_steps))
    eval_end = min(num_steps, t_end + response.max_lag)

    if factual_activations is None:
        cf_spend = spend.copy()
        cf_spend[t_start:t_end, channel_idx] *= float(multiplier)
        _, cf_media_total = compute_media_contribution(cf_spend, response)
        return float(np.sum(cf_media_total[t_start:eval_end] - factual_media_total[t_start:eval_end]))

    cp = response.channels[channel_idx]
    cf_col = spend[:, channel_idx].copy()
    cf_col[t_start:t_end] *= float(multiplier)
    cf_ad = apply_adstock(cf_col, cp.adstock_weights)
    cf_sat = apply_saturation(cf_ad, cp)

    sat_delta = cf_sat[t_start:eval_end] - factual_activations[t_start:eval_end, channel_idx]
    delta = float(np.sum(cp.beta_t[t_start:eval_end] * sat_delta))

    for i, j, eta in response.synergy_pairs:
        if i == channel_idx:
            delta += float(np.sum(eta * sat_delta * factual_activations[t_start:eval_end, j]))
        elif j == channel_idx:
            delta += float(np.sum(eta * factual_activations[t_start:eval_end, i] * sat_delta))
    return delta


def _sample_window(
    rng: np.random.Generator,
    spend_col: np.ndarray,
    num_steps: int,
    win_len: int,
    prefer_active: bool,
    eps: float = 1e-6,
) -> tuple[int, int]:
    """Sample a query/anchor window, optionally biased toward non-zero spend flights."""
    max_start = max(0, num_steps - win_len)
    if prefer_active and max_start > 0:
        for _ in range(12):
            ts = int(rng.integers(0, max_start + 1))
            te = min(num_steps, ts + win_len)
            if float(np.sum(spend_col[ts:te])) > eps:
                return ts, te
        # Fallback: center window around a randomly chosen active week
        nz = np.where(spend_col > eps)[0]
        if nz.size > 0:
            center = int(rng.choice(nz))
            ts = max(0, min(center - win_len // 2, max_start))
            return ts, min(num_steps, ts + win_len)
    ts = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    return ts, min(num_steps, ts + win_len)


def sample_queries_and_anchors(
    rng: np.random.Generator,
    spend: np.ndarray,
    response: ResponseParams,
    factual_media_total: np.ndarray,
    y_iqr: float,
    cfg: PriorConfig,
    factual_activations: np.ndarray | None = None,
) -> InterventionBatch:
    """Sample active-flight counterfactual queries and unified 6-field anchor tokens."""
    num_steps, num_channels = spend.shape
    denom_t = float(max(num_steps - 1, 1))
    scale_y = max(y_iqr, cfg.eps)

    if factual_activations is None:
        factual_activations, _ = compute_media_contribution(spend, response)

    queries = np.zeros((cfg.num_queries, 4), dtype=np.float32)
    targets = np.zeros(cfg.num_queries, dtype=np.float32)

    for q in range(cfg.num_queries):
        ch = int(rng.integers(0, num_channels))
        win_len = int(rng.integers(1, min(13, max(2, num_steps // 2))))
        prefer_active = bool(rng.random() < cfg.active_query_prob)
        t_start, t_end = _sample_window(rng, spend[:, ch], num_steps, win_len, prefer_active, cfg.eps)
        eff_len = max(1, t_end - t_start)
        mult = float(rng.choice(cfg.query_multipliers))

        raw_lift = exact_do_lift(
            spend=spend,
            response=response,
            factual_media_total=factual_media_total,
            channel_idx=ch,
            t_start=t_start,
            t_end=t_end,
            multiplier=mult,
            factual_activations=factual_activations,
        )
        queries[q] = (ch, t_start / denom_t, (t_end - 1) / denom_t, mult)
        # Per-week normalized incremental lift keeps variance stable across window lengths
        targets[q] = raw_lift / (eff_len * scale_y)

    # Optional experimental anchors supporting holdout (m=0), partial holdout (m=0.5), and heavy-up (m=1.5/2.0)
    anchors = np.zeros((cfg.max_anchors, 6), dtype=np.float32)
    anchor_mask = np.zeros(cfg.max_anchors, dtype=bool)
    if cfg.max_anchors > 0 and rng.random() < cfg.anchor_episode_prob:
        n_anc = int(rng.integers(1, cfg.max_anchors + 1))
        chosen_chs = rng.choice(num_channels, size=min(n_anc, num_channels), replace=False)
        for idx, ch in enumerate(chosen_chs):
            ch_i = int(ch)
            win = min(cfg.anchor_window_weeks, max(1, num_steps // 4))
            t_start, t_end = _sample_window(rng, spend[:, ch_i], num_steps, win, True, cfg.eps)
            eff_len = max(1, t_end - t_start)
            anc_mult = float(rng.choice(cfg.query_multipliers))
            true_lift = exact_do_lift(
                spend=spend,
                response=response,
                factual_media_total=factual_media_total,
                channel_idx=ch_i,
                t_start=t_start,
                t_end=t_end,
                multiplier=anc_mult,
                factual_activations=factual_activations,
            )
            true_lift_norm = true_lift / (eff_len * scale_y)
            if cfg.anchor_uninformative_prob > 0.0 and rng.random() < cfg.anchor_uninformative_prob:
                log_lo = float(np.log(max(cfg.anchor_uninformative_se_min, 1e-3)))
                log_hi = float(np.log(max(cfg.anchor_uninformative_se_max, cfg.anchor_uninformative_se_min + 1e-3)))
                lift_se = float(np.exp(rng.uniform(log_lo, log_hi)))
            elif cfg.anchor_noisy_prob > 0.0 and rng.random() < cfg.anchor_noisy_prob:
                se_ratio = float(rng.uniform(max(0.45, cfg.anchor_se_ratio_max), cfg.anchor_noisy_se_ratio_max))
                se_floor = float(np.exp(rng.uniform(np.log(0.15), np.log(1.50))))
                lift_se = max(abs(true_lift_norm) * se_ratio, se_floor)
            else:
                se_ratio = float(rng.uniform(cfg.anchor_se_ratio_min, cfg.anchor_se_ratio_max))
                lift_se = max(abs(true_lift_norm) * se_ratio, 0.03)
            lift_hat = float(rng.normal(true_lift_norm, lift_se))
            anchors[idx] = (ch_i, t_start / denom_t, (t_end - 1) / denom_t, anc_mult, lift_hat, lift_se)
            anchor_mask[idx] = True

    return InterventionBatch(
        queries=queries,
        targets=targets,
        anchors=anchors,
        anchor_mask=anchor_mask,
    )
