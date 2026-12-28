"""Prior configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PriorConfig:
    """Configuration controlling the synthetic marketing SCM prior distribution."""

    name: str = "prior_v2_realistic"

    # Episode dimensions
    time_steps_min: int = 52
    time_steps_max: int = 208
    num_channels_min: int = 2
    num_channels_max: int = 12
    num_controls_min: int = 0
    num_controls_max: int = 6
    max_lag: int = 8

    # Baseline & noise
    seasonality_harmonics: int = 3
    holiday_spike_prob: float = 0.6
    structural_break_prob: float = 0.35
    structural_break_magnitude_min: float = 0.15
    structural_break_magnitude_max: float = 0.25
    student_t_noise_prob: float = 0.4
    student_t_df_min: float = 3.0
    student_t_df_max: float = 10.0
    noise_scale_min: float = 0.05
    noise_scale_max: float = 0.16
    heteroskedasticity_scale: float = 0.3

    # Spend processes
    pulsing_channel_prob: float = 0.45
    zero_inflation_min: float = 0.3
    zero_inflation_max: float = 0.8
    cross_channel_corr_strength: float = 0.55
    endogeneity_alpha: float = 1.0
    endogeneity_beta: float = 3.0
    endogeneity_enabled: bool = True

    # Response mechanisms
    weibull_adstock_prob: float = 0.5
    logistic_saturation_prob: float = 0.5
    tvp_drift_prob: float = 0.4
    tvp_drift_std: float = 0.025
    synergy_prob: float = 0.25
    synergy_scale: float = 0.25

    # Stockouts & extremes
    stockout_prob: float = 0.1
    stockout_drop_min: float = 0.25
    stockout_drop_max: float = 0.7

    # Interventions & experimental anchors
    num_queries: int = 32
    query_multipliers: tuple[float, ...] = (0.0, 0.5, 0.8, 0.9, 1.1, 1.2, 1.5, 2.0)
    active_query_prob: float = 0.85
    anchor_episode_prob: float = 0.5
    max_anchors: int = 2
    anchor_window_weeks: int = 4
    anchor_se_ratio_min: float = 0.05
    anchor_se_ratio_max: float = 0.30

    # v2 realism & sim-to-real alignment
    null_channel_prob: float = 0.20
    price_channel_prob: float = 0.50
    missing_cell_prob: float = 0.02
    lead_confound_prob: float = 0.35
    feedback_prob: float = 0.30
    pantry_loading_prob: float = 0.20
    binary_promo_channel_prob: float = 0.0  # Discrete {0, 1} retail display/mailer/coupon flags

    # v3 Brand-Search demand-harvesting mediator archetype (default off for backward compat)
    brand_search_mediator_prob: float = 0.0
    brand_search_zero_beta_prob: float = 0.40
    brand_search_demand_rho_min: float = 0.65
    brand_search_demand_rho_max: float = 0.92
    brand_search_mediation_strength: float = 0.55

    # Brand KPI / equity tracker dynamics (default off for sales MMM configs)
    bounded_target: bool = False  # Compress target into [0, 100] % survey ceiling
    target_missing_prob: float = 0.0  # Extra missingness on target Y only (e.g. monthly/bi-weekly waves)
    rolling_smooth_window: int = 1  # Optional moving-average smoothing on observed Y (e.g. 4-week tracker)

    # v5 collinearity uncertainty, retail heavy-tail promos, and wide-SNR anchor precision weighting
    collinear_twin_prob: float = 0.0  # Inject near-identical twin channels with anti-correlated beta splits
    collinear_twin_rho_min: float = 0.88
    collinear_twin_rho_max: float = 0.99
    retail_promo_spike_prob: float = 0.0  # Heavy 1.5x-4.0x retail SKU promotional unit surges
    retail_promo_mult_min: float = 1.5
    retail_promo_mult_max: float = 4.0
    anchor_noisy_prob: float = 0.0  # Fraction of anchors drawn from low-SNR / noisy regime
    anchor_noisy_se_ratio_max: float = 1.50
    # v6 uninformative-anchor regime (wide log-uniform SE in normalized IQR units)
    anchor_uninformative_prob: float = 0.0
    anchor_uninformative_se_min: float = 0.30
    anchor_uninformative_se_max: float = 15.0

    # Normalization constants
    eps: float = 1e-6

    @classmethod
    def from_yaml(cls, path: str | Path) -> PriorConfig:
        """Load a PriorConfig from a YAML file."""
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown keys in prior config {path}: {sorted(unknown)}")
        if "query_multipliers" in raw and isinstance(raw["query_multipliers"], list):
            raw["query_multipliers"] = tuple(float(x) for x in raw["query_multipliers"])
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}
