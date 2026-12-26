"""Empirical-Bayes prior bridges from MarketCausal-PFN to PyMC-Marketing and Google Meridian.

All exported standard deviations are tempered (default ``temper_factor=2.5``) to prevent
double-counting the observational data when feeding PFN-derived priors into a second
Bayesian MMM (NUTS MCMC) fitted on the same historical series.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import polars as pl

from marketcausal_pfn.model.inference import MarketCausalPFNInference

_Z90 = 3.289707253902945  # 2 * Phi^{-1}(0.95) for converting 90% CI width -> 1-sigma


def export_pymc_lift_priors(
    inference: MarketCausalPFNInference,
    channel_window_spend: dict[str, float],
    t_start: int,
    t_end: int,
    multipliers: Sequence[float] = (0.5, 1.5),
    temper_factor: float = 2.5,
    as_polars: bool = False,
) -> list[dict[str, Any]] | pl.DataFrame:
    """Export tempered lift-test rows formatted for PyMC-Marketing's ``add_lift_test_measurements``.

    Each row follows PyMC-Marketing's lift-test schema:
      - ``channel``: channel name
      - ``x``: baseline window spend
      - ``delta_x``: spend change ``(multiplier - 1.0) * x``
      - ``delta_y``: PFN expected incremental outcome change
      - ``sigma``: tempered standard error ``temper_factor * (ci90_hi - ci90_lo) / 3.29``
    """
    if temper_factor < 1.0:
        raise ValueError(f"temper_factor should be >= 1.0 to avoid double-counting data, got {temper_factor}")
    channels = [c for c, s in channel_window_spend.items() if float(s) > 0.0]
    if not channels:
        raise ValueError("channel_window_spend must contain at least one channel with positive spend.")

    queries = [(ch, int(t_start), int(t_end), float(m)) for ch in channels for m in multipliers if abs(float(m) - 1.0) > 1e-6]
    if not queries:
        raise ValueError("multipliers must include at least one value != 1.0.")

    ests = inference.do_batch(queries)
    rows: list[dict[str, Any]] = []
    for (ch, _, _, mult), est in zip(queries, ests):
        x_base = float(channel_window_spend[ch])
        delta_x = (mult - 1.0) * x_base
        raw_sigma = max((est.ci90[1] - est.ci90[0]) / _Z90, 1e-6)
        tempered_sigma = float(temper_factor * raw_sigma)
        rows.append(
            {
                "channel": ch,
                "x": x_base,
                "delta_x": float(delta_x),
                "delta_y": float(est.mean_lift),
                "sigma": tempered_sigma,
                "raw_sigma": float(raw_sigma),
                "temper_factor": float(temper_factor),
                "multiplier": float(mult),
                "ci90_low": float(est.ci90[0]),
                "ci90_high": float(est.ci90[1]),
            }
        )

    return pl.DataFrame(rows) if as_polars else rows


def export_meridian_roi_priors(
    inference: MarketCausalPFNInference,
    channel_window_spend: dict[str, float],
    t_start: int,
    t_end: int,
    multiplier: float = 0.0,
    temper_factor: float = 2.5,
    min_roi_floor: float = 0.05,
) -> dict[str, Any]:
    """Export tempered per-channel ROI priors formatted for Google Meridian's ``PriorDistribution``.

    Computes both:
      - Moment-matched ``LogNormal(loc, scale)`` parameters (Meridian's default positive ``roi_m`` prior)
      - ``Normal(loc, scale)`` parameters (recommended when a channel's 90% CI crosses zero,
        such as potentially zero-incrementality Brand Search).
    """
    if temper_factor < 1.0:
        raise ValueError(f"temper_factor should be >= 1.0 to avoid double-counting data, got {temper_factor}")
    if abs(float(multiplier) - 1.0) < 1e-6:
        raise ValueError("multiplier must be != 1.0 to compute implied incremental ROI.")

    channels = list(channel_window_spend.keys())
    if not channels:
        raise ValueError("channel_window_spend must contain at least one channel.")

    queries = [(ch, int(t_start), int(t_end), float(multiplier)) for ch in channels]
    ests = inference.do_batch(queries)

    per_channel: list[dict[str, Any]] = []
    ln_locs, ln_scales, norm_locs, norm_scales = [], [], [], []

    for ch, est in zip(channels, ests):
        x_base = max(float(channel_window_spend[ch]), 0.0)
        delta_x = (float(multiplier) - 1.0) * x_base
        if abs(delta_x) <= 1e-8:
            roi_mean = 0.0
            roi_sd = 1.0
            crosses_zero = True
        else:
            # For holdout (multiplier=0.0): delta_x < 0 and mean_lift < 0 => positive ROI
            roi_mean = float(est.mean_lift / delta_x)
            raw_sd = max((est.ci90[1] - est.ci90[0]) / (_Z90 * abs(delta_x)), 1e-4)
            roi_sd = float(temper_factor * raw_sd)
            roi_lo = float(est.ci90[0] / delta_x)
            roi_hi = float(est.ci90[1] / delta_x)
            crosses_zero = bool(min(roi_lo, roi_hi) <= 0.0 <= max(roi_lo, roi_hi))

        # Moment-matched LogNormal(loc, scale) for Meridian's default roi_m
        mu_pos = max(roi_mean, float(min_roi_floor))
        var_ratio = (roi_sd / mu_pos) ** 2
        ln_scale = float(math.sqrt(math.log1p(max(var_ratio, 1e-6))))
        ln_loc = float(math.log(mu_pos) - 0.5 * (ln_scale**2))

        ln_locs.append(ln_loc)
        ln_scales.append(ln_scale)
        norm_locs.append(float(roi_mean))
        norm_scales.append(float(roi_sd))

        per_channel.append(
            {
                "channel": ch,
                "window_spend": x_base,
                "roi_mean": float(roi_mean),
                "roi_sd_tempered": float(roi_sd),
                "crosses_zero": crosses_zero,
                "recommended_family": "Normal" if crosses_zero else "LogNormal",
                "lognormal_loc": ln_loc,
                "lognormal_scale": ln_scale,
                "normal_loc": float(roi_mean),
                "normal_scale": float(roi_sd),
            }
        )

    return {
        "framework": "google_meridian",
        "t_start": int(t_start),
        "t_end": int(t_end),
        "multiplier": float(multiplier),
        "temper_factor": float(temper_factor),
        "channels": channels,
        "meridian_arrays": {
            "lognormal_loc": ln_locs,
            "lognormal_scale": ln_scales,
            "normal_loc": norm_locs,
            "normal_scale": norm_scales,
        },
        "per_channel": per_channel,
    }
