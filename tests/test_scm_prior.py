"""Unit tests for the synthetic marketing SCM prior engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.generator import ROLE_MEDIA, ROLE_TARGET, SyntheticSCMGenerator
from marketcausal_pfn.scm_prior.interventions import exact_do_lift
from marketcausal_pfn.scm_prior.spend_process import generate_spend
from marketcausal_pfn.scm_prior.transforms import compute_media_contribution, sample_response_params

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "filename",
    ["prior_v1_clean.yaml", "prior_v2_realistic.yaml", "prior_v3_adversarial.yaml"],
)
def test_curriculum_configs_load(filename: str) -> None:
    cfg = PriorConfig.from_yaml(CONFIG_DIR / filename)
    assert cfg.time_steps_min <= cfg.time_steps_max
    assert cfg.num_channels_min <= cfg.num_channels_max
    assert cfg.num_queries > 0


def test_exact_do_identity_and_monotonicity() -> None:
    cfg = PriorConfig.from_yaml(CONFIG_DIR / "prior_v1_clean.yaml")
    rng = np.random.default_rng(7)
    u = rng.normal(size=80).astype(np.float32)
    spend_out = generate_spend(rng, num_steps=80, num_channels=3, latent_demand=u, cfg=cfg)
    resp = sample_response_params(rng, spend_out.spend, baseline_median=20.0, cfg=cfg)
    _, factual = compute_media_contribution(spend_out.spend, resp)

    # multiplier=1.0 must produce exactly 0.0 incremental outcome
    lift_id = exact_do_lift(spend_out.spend, resp, factual, channel_idx=1, t_start=10, t_end=18, multiplier=1.0)
    assert abs(lift_id) < 1e-4

    # With non-negative beta_t and zero synergy, higher spend multiplier >= lower multiplier
    lift_0 = exact_do_lift(spend_out.spend, resp, factual, channel_idx=1, t_start=10, t_end=18, multiplier=0.0)
    lift_2 = exact_do_lift(spend_out.spend, resp, factual, channel_idx=1, t_start=10, t_end=18, multiplier=2.0)
    assert lift_0 <= 1e-4
    assert lift_2 >= -1e-4
    assert lift_2 >= lift_0


def test_generator_batch_shapes_and_finiteness() -> None:
    cfg = PriorConfig.from_yaml(CONFIG_DIR / "prior_v3_adversarial.yaml")
    gen = SyntheticSCMGenerator(cfg, seed=123)
    batch = gen.sample_batch(batch_size=6)

    b, t, v = batch.x_obs.shape
    assert b == 6
    assert cfg.time_steps_min <= t <= cfg.time_steps_max
    assert v == 1 + cfg.num_channels_max + cfg.num_controls_max + (1 if cfg.price_channel_prob > 0 else 0)
    assert batch.v_type[:, 0].eq(ROLE_TARGET).all()
    assert batch.v_type[:, 1].eq(ROLE_MEDIA).all()
    assert batch.queries.shape == (6, cfg.num_queries, 4)
    assert batch.targets.shape == (6, cfg.num_queries)
    assert batch.anchors.shape == (6, cfg.max_anchors, 6)
    assert batch.x_obs.isfinite().all()
    assert batch.targets.isfinite().all()
    assert (batch.y_iqr > 0).all()


def test_fast_exact_do_lift_matches_full() -> None:
    cfg = PriorConfig.from_yaml(CONFIG_DIR / "prior_v2_realistic.yaml")
    rng = np.random.default_rng(21)
    u = rng.normal(size=60).astype(np.float32)
    spend_out = generate_spend(rng, num_steps=60, num_channels=4, latent_demand=u, cfg=cfg)
    resp = sample_response_params(rng, spend_out.spend, baseline_median=25.0, cfg=cfg)
    acts, factual = compute_media_contribution(spend_out.spend, resp)

    for ch in range(4):
        full = exact_do_lift(spend_out.spend, resp, factual, ch, 8, 16, 1.5, factual_activations=None)
        fast = exact_do_lift(spend_out.spend, resp, factual, ch, 8, 16, 1.5, factual_activations=acts)
        assert abs(full - fast) < 1e-3


def test_brand_search_mediator_archetype() -> None:
    cfg = PriorConfig.from_yaml(CONFIG_DIR / "prior_v3_adversarial.yaml")
    # Force Brand-Search Mediator in every episode
    forced = PriorConfig(**{**cfg.to_dict(), "brand_search_mediator_prob": 1.0, "num_channels_min": 4, "num_channels_max": 4})
    gen = SyntheticSCMGenerator(forced, seed=77)

    max_y_corrs = []
    min_lifts = []
    for _ in range(40):
        ep = gen.sample_episode(num_steps=104, num_channels=4)
        x = ep["x_obs"]
        assert isinstance(x, np.ndarray)
        y = x[:, 0]
        corrs = [
            float(np.corrcoef(y, x[:, 1 + k])[0, 1]) if np.std(x[:, 1 + k]) > 1e-6 else 0.0
            for k in range(4)
        ]
        max_y_corrs.append(max(corrs))
        # At least one query target should be near zero (from the zero/tiny-beta brand search channel)
        min_lifts.append(float(np.min(np.abs(ep["targets"]))))

    assert float(np.median(max_y_corrs)) > 0.55
    assert float(np.median(min_lifts)) < 0.02


def test_brand_kpi_prior_config_and_generation() -> None:
    cfg = PriorConfig.from_yaml(CONFIG_DIR / "prior_brand_kpi.yaml")
    assert cfg.max_lag == 24
    assert cfg.bounded_target is True
    assert cfg.target_missing_prob > 0.0

    gen = SyntheticSCMGenerator(cfg, seed=314)
    batch = gen.sample_batch(batch_size=4)
    assert batch.x_obs.isfinite().all()
    assert batch.targets.isfinite().all()
    # Target column should have noticeably more missingness than media columns due to sparse survey waves
    target_miss = float((~batch.x_mask[:, :, 0]).float().mean().item())
    media_miss = float((~batch.x_mask[:, :, 1]).float().mean().item())
    assert target_miss > media_miss + 0.10
