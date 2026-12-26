"""Unit tests for the 3-tier evaluation harnesses and DuckDB dataset loaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from marketcausal_pfn.eval.datasets import load_dominicks_category
from marketcausal_pfn.eval.rct_confound_bench import (
    ate_relative_error,
    compute_qini_score,
    create_confounded_rct_split,
    empirical_coverage,
)
from marketcausal_pfn.eval.retail_panel_bench import compute_did_lift, evaluate_promo_alignment
from marketcausal_pfn.eval.semi_synthetic_bench import (
    build_semi_synthetic_case,
    iroas_mape,
    true_case_lift,
)


def test_dominicks_duckdb_loader(tmp_path: Path) -> None:
    csv_path = tmp_path / "dominicks_sample.csv"
    rows = ["UPC,STORE,WEEK,MOVE,PRICE,SALE"]
    for week in range(1, 12):
        sale = "S" if week in (4, 5) else ""
        rows.append(f"1001,10,{week},50,2.50,{sale}")
        rows.append(f"1002,10,{week},20,1.50,")
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    df = load_dominicks_category(csv_path, min_weeks=10)
    assert df.height == 11
    assert set(["store_id", "week_id", "units", "avg_price", "deal_B", "deal_C", "deal_S"]).issubset(
        df.columns
    )
    assert df.filter(df["week_id"] == 4)["deal_S"].item() == 1.0
    assert df.filter(df["week_id"] == 1)["deal_S"].item() == 0.0


def test_tier1_rct_confound_split_and_metrics() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    history = rng.normal(0.0, 1.0, size=n)
    treatment = rng.integers(0, 2, size=n)
    # True ATE = 0.05; strong confounding via history
    outcome = (rng.random(n) < np.clip(0.15 + 0.08 * history + 0.05 * treatment, 0.01, 0.99)).astype(float)

    split = create_confounded_rct_split(treatment, outcome, history, seed=42)
    # Naive observational diff should be severely upward-biased relative to true RCT ATE
    assert abs(split.naive_obs_diff - split.true_ate) > 0.03
    assert ate_relative_error(split.true_ate, split.true_ate) == 0.0
    assert empirical_coverage(np.array([1.0, 2.0]), np.array([0.5, 3.0]), np.array([1.5, 4.0])) == 0.5
    qini = compute_qini_score(treatment, outcome, history + 0.5 * treatment)
    assert np.isfinite(qini)


def test_tier2_did_lift_recovery() -> None:
    t = 40
    control = np.full(t, 100.0)
    treated = np.full(t, 120.0)
    treated[20:24] += 15.0  # Exact +15/week lift => +60 total

    res = compute_did_lift(treated, control, event_start=20, event_end=24, pre_window=8)
    assert abs(res.lift_per_week - 15.0) < 1e-6
    assert abs(res.total_lift - 60.0) < 1e-6

    align = evaluate_promo_alignment(np.array([10.0, -5.0, 20.0]), np.array([12.0, -4.0, 18.0]))
    assert align["pearson_r"] > 0.98
    assert align["sign_agreement"] == 1.0


def test_tier3_semi_synthetic_case() -> None:
    rng = np.random.default_rng(3)
    real_baseline = 50.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, 52)) + rng.normal(0, 2.0, size=52)
    real_baseline = np.maximum(real_baseline, 5.0)

    case = build_semi_synthetic_case(real_baseline, num_channels=3, horizon_weeks=52, seed=9)
    assert case.y_obs.shape == (52,)
    lift_1 = true_case_lift(case, channel_idx=0, t_start=10, t_end=14, multiplier=1.0)
    assert abs(lift_1) < 1e-4
    assert iroas_mape(np.array([2.0]), np.array([2.0]), np.array([10.0])) == 0.0


def test_tier3_runner_end_to_end(tmp_path: Path) -> None:
    from marketcausal_pfn.eval.run_tier3 import run_tier3_benchmark
    from marketcausal_pfn.training.train import TrainConfig, train

    ckpt_dir = tmp_path / "ckpt"
    cfg = TrainConfig(
        total_steps=1,
        batch_size=2,
        warmup_steps=1,
        log_every=1,
        save_every=0,
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
        output_dir=str(ckpt_dir),
        seed=5,
        device="cpu",
        precision="fp32",
        tiny=True,
    )
    train(cfg)

    rng = np.random.default_rng(1)
    baseline = np.maximum(100.0 + 20.0 * np.sin(np.linspace(0, 6 * np.pi, 60)) + rng.normal(0, 5.0, 60), 10.0)
    report = run_tier3_benchmark(
        checkpoint_path=ckpt_dir / "marketcausal_latest.pt",
        real_baseline=baseline,
        config_path=Path(__file__).resolve().parents[1] / "configs" / "prior_v2_realistic.yaml",
        horizons=(26, 52),
        cases_per_horizon=2,
        num_channels=3,
        seed=7,
        device="cpu",
    )
    assert "26w" in report["horizons"]
    assert "52w" in report["horizons"]
    assert "pfn" in report["horizons"]["26w"]
    assert "ridge_adstock" in report["horizons"]["26w"]


def test_brand_search_stress_runner(tmp_path: Path) -> None:
    from marketcausal_pfn.eval.run_brand_search_bench import run_brand_search_stress_test
    from marketcausal_pfn.training.train import TrainConfig, train

    ckpt_dir = tmp_path / "ckpt"
    train(
        TrainConfig(
            total_steps=1,
            batch_size=2,
            warmup_steps=1,
            log_every=1,
            save_every=0,
            config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
            output_dir=str(ckpt_dir),
            seed=2,
            device="cpu",
            precision="fp32",
            tiny=True,
        )
    )
    rng = np.random.default_rng(3)
    baseline = np.maximum(500.0 + 80.0 * np.sin(np.linspace(0, 6 * np.pi, 70)) + rng.normal(0, 15.0, 70), 50.0)
    report = run_brand_search_stress_test(
        checkpoint_path=ckpt_dir / "marketcausal_latest.pt",
        real_baseline=baseline,
        num_cases=2,
        horizon_weeks=60,
        seed=10,
        device="cpu",
    )
    assert report["mean_brand_sales_corr"] > 0.5
    assert "pfn_anchored" in report["brand_search_hallucination_mae"]
