"""Synthetic baseline sales, latent demand confounders, breaks, and noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig


@dataclass
class BaselineOutput:
    """Outputs of baseline sales and latent confounder generation."""

    latent_demand: np.ndarray  # [T] standardized AR(1) + harmonic + holiday confounder U_t
    baseline: np.ndarray  # [T] noiseless baseline sales B_t (positive)
    noise: np.ndarray  # [T] heteroskedastic Gaussian / Student-t observation noise
    controls: np.ndarray  # [T, M] observed control covariates (standardized)
    control_effects: np.ndarray  # [T] additive contribution of observed controls
    stockout_mask: np.ndarray  # [T] boolean mask where stockout drops occurred


def _sample_ar1(rng: np.random.Generator, num_steps: int, phi: float) -> np.ndarray:
    """Sample a stationary unit-variance AR(1) process."""
    eps = rng.normal(0.0, np.sqrt(max(1.0 - phi**2, 1e-4)), size=num_steps)
    out = np.zeros(num_steps, dtype=np.float32)
    out[0] = rng.normal(0.0, 1.0)
    for t in range(1, num_steps):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def generate_baseline(
    rng: np.random.Generator,
    num_steps: int,
    num_controls: int,
    cfg: PriorConfig,
) -> BaselineOutput:
    """Generate latent demand U_t, baseline B_t, controls, structural breaks, and noise."""
    t_idx = np.arange(num_steps, dtype=np.float32)
    t_norm = t_idx / max(num_steps - 1, 1)

    # 1. Latent AR(1) demand shock U_t
    phi = float(rng.uniform(0.3, 0.88))
    u_ar = _sample_ar1(rng, num_steps, phi)

    # 2. Annual Fourier seasonality (period = 52 weeks)
    season = np.zeros(num_steps, dtype=np.float32)
    for h in range(1, cfg.seasonality_harmonics + 1):
        amp = float(rng.uniform(0.02, 0.25) / h)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        season += amp * np.sin(2.0 * np.pi * h * t_idx / 52.0 + phase)

    # 3. Holiday / retail peak spikes (with annual repeat for realistic skewness & kurtosis)
    holidays = np.zeros(num_steps, dtype=np.float32)
    if rng.random() < cfg.holiday_spike_prob:
        n_annual_peaks = int(rng.integers(1, 4))
        base_weeks = rng.choice(52, size=n_annual_peaks, replace=False)
        for bw in base_weeks:
            amp = float(rng.uniform(0.45, 1.15))
            # Repeat every 52 weeks (with +/-1 week jitter) like Black Friday / Q4 peaks
            for year_off in range(0, num_steps, 52):
                loc = int(year_off + bw + rng.integers(-1, 2))
                if 0 <= loc < num_steps:
                    holidays[loc] = max(holidays[loc], amp * float(rng.uniform(0.85, 1.15)))
                    # Occasional adjacent shoulder week (e.g., Cyber Monday / pre-holiday)
                    if loc + 1 < num_steps and rng.random() < 0.5:
                        holidays[loc + 1] = max(holidays[loc + 1], 0.45 * amp)

    # Combine into latent demand confounder U_t (standardized)
    u_raw = 0.6 * u_ar + 1.5 * season + 1.1 * holidays
    u_std = float(np.std(u_raw))
    latent_demand = ((u_raw - np.mean(u_raw)) / (u_std + cfg.eps)).astype(np.float32)

    # 4. Baseline level + trend + structural breaks
    base_level = float(np.exp(rng.normal(2.5, 0.6)))  # ~5 to ~40 raw scale
    trend_slope = float(rng.normal(0.0, 0.22))
    trend = trend_slope * (t_norm - 0.5)

    breaks = np.zeros(num_steps, dtype=np.float32)
    if cfg.structural_break_prob > 0.0 and rng.random() < cfg.structural_break_prob:
        low_t = max(1, int(0.15 * num_steps))
        high_t = max(low_t + 1, int(0.85 * num_steps))
        break_t = int(rng.integers(low_t, high_t))
        mag = float(
            rng.uniform(cfg.structural_break_magnitude_min, cfg.structural_break_magnitude_max)
        )
        sign = -1.0 if rng.random() < 0.5 else 1.0
        breaks[break_t:] = sign * mag

    log_baseline = np.log(base_level) + trend + season + 0.85 * holidays + breaks + 0.22 * u_ar
    baseline = np.exp(np.clip(log_baseline, -4.0, 12.0)).astype(np.float32)

    # 5. Optional stockout drops
    stockout_mask = np.zeros(num_steps, dtype=bool)
    if cfg.stockout_prob > 0.0 and rng.random() < cfg.stockout_prob:
        n_drops = int(rng.integers(1, max(2, num_steps // 26 + 1)))
        drop_locs = rng.choice(num_steps, size=min(n_drops, num_steps), replace=False)
        drop_frac = rng.uniform(
            cfg.stockout_drop_min, cfg.stockout_drop_max, size=len(drop_locs)
        ).astype(np.float32)
        baseline[drop_locs] *= 1.0 - drop_frac
        stockout_mask[drop_locs] = True

    # 6. Observed controls (e.g., price index, macro, competitor promo)
    controls = np.zeros((num_steps, num_controls), dtype=np.float32)
    control_effects = np.zeros(num_steps, dtype=np.float32)
    for m in range(num_controls):
        c_phi = float(rng.uniform(0.2, 0.85))
        c_raw = _sample_ar1(rng, num_steps, c_phi)
        # Allow partial correlation with latent demand (confounding proxy)
        corr_u = float(rng.uniform(-0.4, 0.4))
        c_series = c_raw + corr_u * latent_demand
        c_series = (c_series - np.mean(c_series)) / (np.std(c_series) + cfg.eps)
        controls[:, m] = c_series.astype(np.float32)
        beta_m = float(rng.normal(0.0, 0.08 * np.median(baseline)))
        control_effects += beta_m * controls[:, m]

    # 7. Mixture of Gaussian and heavy-tailed Student-t noise with heteroskedasticity
    noise_scale = float(rng.uniform(cfg.noise_scale_min, cfg.noise_scale_max))
    if cfg.student_t_noise_prob > 0.0 and rng.random() < cfg.student_t_noise_prob:
        df = float(rng.uniform(cfg.student_t_df_min, cfg.student_t_df_max))
        raw_eps = rng.standard_t(df=df, size=num_steps)
        # Normalize variance for df > 2 so noise_scale remains interpretable
        raw_eps *= np.sqrt(max(df - 2.0, 0.5) / df)
    else:
        raw_eps = rng.normal(0.0, 1.0, size=num_steps)

    base_scale = np.maximum(baseline, cfg.eps)
    hetero = 1.0 + cfg.heteroskedasticity_scale * (
        base_scale / (float(np.median(base_scale)) + cfg.eps) - 1.0
    )
    hetero = np.clip(hetero, 0.25, 3.0)
    noise = (noise_scale * float(np.median(base_scale)) * hetero * raw_eps).astype(np.float32)

    return BaselineOutput(
        latent_demand=latent_demand,
        baseline=baseline,
        noise=noise,
        controls=controls,
        control_effects=control_effects,
        stockout_mask=stockout_mask,
    )
