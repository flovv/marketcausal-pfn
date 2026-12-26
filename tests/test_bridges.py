"""Unit tests for PyMC-Marketing and Google Meridian prior export bridges."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from marketcausal_pfn.bridges import export_meridian_roi_priors, export_pymc_lift_priors
from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig


def _fitted_tiny_inference() -> tuple[MarketCausalPFNInference, dict[str, float]]:
    model = MarketCausalPFN(ModelConfig.tiny())
    inf = MarketCausalPFNInference(model, device="cpu")
    rng = np.random.default_rng(42)
    t = 40
    y = rng.normal(1000.0, 120.0, size=t)
    media = {
        "tv": rng.uniform(50.0, 150.0, size=t),
        "search": rng.uniform(20.0, 80.0, size=t),
        "social": rng.uniform(10.0, 40.0, size=t),
    }
    inf.fit_arrays(y=y, media=media)
    win_spend = {k: float(np.sum(v[32:36])) for k, v in media.items()}
    return inf, win_spend


def test_export_pymc_lift_priors_schema_and_tempering() -> None:
    inf, win_spend = _fitted_tiny_inference()
    df = export_pymc_lift_priors(
        inf, win_spend, t_start=32, t_end=36, multipliers=(0.5, 1.5), temper_factor=2.5, as_polars=True
    )
    assert isinstance(df, pl.DataFrame)
    assert df.height == 6  # 3 channels x 2 multipliers
    assert {"channel", "x", "delta_x", "delta_y", "sigma"}.issubset(df.columns)
    assert (df["sigma"] > 0).all()
    assert np.allclose(df["sigma"].to_numpy(), 2.5 * df["raw_sigma"].to_numpy())

    with pytest.raises(ValueError):
        export_pymc_lift_priors(inf, win_spend, t_start=32, t_end=36, temper_factor=0.5)


def test_export_meridian_roi_priors_moment_matching() -> None:
    inf, win_spend = _fitted_tiny_inference()
    out = export_meridian_roi_priors(inf, win_spend, t_start=32, t_end=36, multiplier=0.0, temper_factor=2.5)
    assert out["framework"] == "google_meridian"
    assert out["channels"] == ["tv", "search", "social"]
    arrs = out["meridian_arrays"]
    assert len(arrs["lognormal_loc"]) == 3
    assert len(arrs["lognormal_scale"]) == 3

    for ch_info in out["per_channel"]:
        loc = ch_info["lognormal_loc"]
        scale = ch_info["lognormal_scale"]
        assert math.isfinite(loc) and scale > 0.0
        # Moment-matched LogNormal mean must equal max(roi_mean, min_roi_floor=0.05)
        ln_mean = math.exp(loc + 0.5 * scale * scale)
        expected_mu = max(ch_info["roi_mean"], 0.05)
        assert abs(ln_mean - expected_mu) / expected_mu < 1e-3
