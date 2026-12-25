"""Exact do()-interventions, counterfactual queries, and experimental anchor tokens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.transforms import ResponseParams, compute_media_contribution


@dataclass
class InterventionBatch:
    """Queries, exact noise-free counterfactual lifts, and optional experimental anchors."""

    queries: np.ndarray  # [N_qry, 4]: (channel_idx, t_start_norm, t_end_norm, multiplier)
    targets: np.ndarray  # [N_qry]: normalized incremental outcome Delta Y*
    anchors: np.ndarray  # [max_anchors, 5]: (channel_idx, t_start_norm, t_end_norm, lift_hat, lift_se)
    anchor_mask: np.ndarray  # [max_anchors]: bool (True where valid anchor exists)


def exact_do_lift(
    spend: np.ndarray,
    response: ResponseParams,
    factual_media_total: np.ndarray,
    channel_idx: int,
    t_start: int,
    t_end: int,
    multiplier: float,
) -> float:
    """Compute exact noise-free incremental outcome from clamping S_{k, t_start:t_end}."""
    num_steps = spend.shape[0]
    t_start = max(0, min(t_start, num_steps - 1))
    t_end = max(t_start + 1, min(t_end, num_steps))
    eval_end = min(num_steps, t_end + response.max_lag)

    cf_spend = spend.copy()
    cf_spend[t_start:t_end, channel_idx] *= float(multiplier)

    _, cf_media_total = compute_media_contribution(cf_spend, response)
    delta = np.sum(cf_media_total[t_start:eval_end] - factual_media_total[t_start:eval_end])
    return float(delta)


def sample_queries_and_anchors(
    rng: np.random.Generator,
    spend: np.ndarray,
    response: ResponseParams,
    factual_media_total: np.ndarray,
    y_iqr: float,
    cfg: PriorConfig,
) -> InterventionBatch:
    """Sample interventional counterfactual queries and optional geo-lift anchor tokens."""
    num_steps, num_channels = spend.shape
    denom_t = float(max(num_steps - 1, 1))
    scale_y = max(y_iqr, cfg.eps)

    queries = np.zeros((cfg.num_queries, 4), dtype=np.float32)
    targets = np.zeros(cfg.num_queries, dtype=np.float32)

    for q in range(cfg.num_queries):
        ch = int(rng.integers(0, num_channels))
        win_len = int(rng.integers(1, min(13, max(2, num_steps // 2))))
        t_start = int(rng.integers(0, max(1, num_steps - win_len)))
        t_end = min(num_steps, t_start + win_len)
        mult = float(rng.choice(cfg.query_multipliers))

        raw_lift = exact_do_lift(
            spend=spend,
            response=response,
            factual_media_total=factual_media_total,
            channel_idx=ch,
            t_start=t_start,
            t_end=t_end,
            multiplier=mult,
        )
        queries[q] = (ch, t_start / denom_t, (t_end - 1) / denom_t, mult)
        # Express normalized incremental lift per window in robust target IQR units
        targets[q] = raw_lift / scale_y

    # Optional experimental anchors (simulating holdout / geo-lift tests)
    anchors = np.zeros((cfg.max_anchors, 5), dtype=np.float32)
    anchor_mask = np.zeros(cfg.max_anchors, dtype=bool)
    if cfg.max_anchors > 0 and rng.random() < cfg.anchor_episode_prob:
        n_anc = int(rng.integers(1, cfg.max_anchors + 1))
        chosen_chs = rng.choice(num_channels, size=min(n_anc, num_channels), replace=False)
        for idx, ch in enumerate(chosen_chs):
            ch_i = int(ch)
            win = min(cfg.anchor_window_weeks, max(1, num_steps // 4))
            t_start = int(rng.integers(0, max(1, num_steps - win)))
            t_end = min(num_steps, t_start + win)
            # Geo-lift holdout measures effect of removing channel (do(S=0) -> negative delta)
            # Store positive incremental lift of the active spend window: Y_obs - Y(do(0))
            true_lift = -exact_do_lift(
                spend=spend,
                response=response,
                factual_media_total=factual_media_total,
                channel_idx=ch_i,
                t_start=t_start,
                t_end=t_end,
                multiplier=0.0,
            )
            true_lift_norm = true_lift / scale_y
            se_ratio = float(rng.uniform(cfg.anchor_se_ratio_min, cfg.anchor_se_ratio_max))
            lift_se = max(abs(true_lift_norm) * se_ratio, 0.05)
            lift_hat = float(rng.normal(true_lift_norm, lift_se))
            anchors[idx] = (ch_i, t_start / denom_t, (t_end - 1) / denom_t, lift_hat, lift_se)
            anchor_mask[idx] = True

    return InterventionBatch(
        queries=queries,
        targets=targets,
        anchors=anchors,
        anchor_mask=anchor_mask,
    )
