"""Unit tests for uncertainty-aware budget optimizer and MarketCausalToolService."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from marketcausal_pfn.mcp_server import MarketCausalToolService, _experiment_trust_diagnostic
from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.optimizer import _pava_nondecreasing, estimate_marginal_iroas, optimize_budget_allocation
from marketcausal_pfn.training.train import TrainConfig, train

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_pava_and_estimate_marginal_iroas() -> None:
    proj = _pava_nondecreasing(np.array([1.0, 3.0, 2.0, 5.0, 4.0]))
    assert np.all(np.diff(proj) >= -1e-12)
    assert np.allclose(proj, [1.0, 2.5, 2.5, 4.5, 4.5])

    model = MarketCausalPFN(ModelConfig.tiny())
    inf = MarketCausalPFNInference(model, device="cpu")
    rng = np.random.default_rng(23)
    t = 40
    y = rng.normal(1000.0, 120.0, size=t)
    media = {
        "tv": rng.uniform(20.0, 80.0, size=t),
        "search": rng.uniform(10.0, 40.0, size=t),
    }
    inf.fit_arrays(y=y, media=media)
    win_spend = {k: float(np.sum(v[24:40])) for k, v in media.items()}
    mroi = estimate_marginal_iroas(inf, win_spend, t_start=24, t_end=40)
    assert set(mroi.keys()) == {"tv", "search"}
    for val in mroi.values():
        assert np.isfinite(val) and val >= 0.0


def test_budget_optimizer_respects_budget_and_bounds() -> None:
    model = MarketCausalPFN(ModelConfig.tiny())
    inf = MarketCausalPFNInference(model, device="cpu")

    rng = np.random.default_rng(17)
    t = 40
    y = rng.normal(1000.0, 120.0, size=t)
    media = {
        "tv": rng.uniform(20.0, 80.0, size=t),
        "search": rng.uniform(10.0, 40.0, size=t),
        "social": rng.uniform(5.0, 25.0, size=t),
    }
    inf.fit_arrays(y=y, media=media)
    win_spend = {k: float(np.sum(v[32:36])) for k, v in media.items()}
    total_cur = sum(win_spend.values())

    res = optimize_budget_allocation(
        inference=inf,
        channel_window_spend=win_spend,
        t_start=32,
        t_end=36,
        total_budget=total_cur,
        min_mult=0.5,
        max_mult=1.5,
        risk_aversion=0.25,
    )
    assert res.allocated_total_spend <= total_cur * 1.001
    assert len(res.allocations) == 3
    for a in res.allocations:
        assert 0.5 - 1e-4 <= a.multiplier <= 1.5 + 1e-4
        assert a.ci90[0] <= a.ci50[0] <= a.ci50[1] <= a.ci90[1]
        assert a.marginal_iroas >= 0.0


def test_experiment_trust_diagnostics() -> None:
    hi = _experiment_trust_diagnostic(lift_hat=100.0, lift_se=20.0)
    mod = _experiment_trust_diagnostic(lift_hat=100.0, lift_se=50.0)
    noisy = _experiment_trust_diagnostic(lift_hat=100.0, lift_se=120.0)
    assert hi["trust_tier"] == "HIGH"
    assert mod["trust_tier"] == "MODERATE"
    assert noisy["trust_tier"] == "LOW_NOISY_WARNING"


def test_mcp_tool_service_end_to_end(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    cfg = TrainConfig(
        total_steps=1,
        batch_size=2,
        warmup_steps=1,
        log_every=1,
        save_every=0,
        config_dir=str(CONFIG_DIR),
        output_dir=str(ckpt_dir),
        seed=4,
        device="cpu",
        precision="fp32",
        tiny=True,
    )
    train(cfg)

    # Create a small synthetic weekly CSV
    csv_path = tmp_path / "brand.csv"
    rng = np.random.default_rng(9)
    lines = ["sales,tv,search,price"]
    for _ in range(36):
        lines.append(
            f"{rng.uniform(800, 1200):.2f},{rng.uniform(20, 60):.2f},{rng.uniform(10, 30):.2f},{rng.uniform(9, 11):.2f}"
        )
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    svc = MarketCausalToolService(default_checkpoint=ckpt_dir / "marketcausal_latest.pt", device="cpu")
    loaded = svc.load_brand_data(
        csv_path=str(csv_path),
        target_col="sales",
        media_cols=["tv", "search"],
        price_cols=["price"],
    )
    assert loaded["status"] == "loaded"
    assert loaded["num_weeks"] == 36

    curve = svc.estimate_response_curves("tv", t_start=30, t_end=34, multipliers=[0.0, 1.0, 2.0])
    assert len(curve["points"]) == 3

    sim = svc.simulate_do_intervention("search", t_start=30, t_end=34, multiplier=1.5)
    assert "certainty_tier" in sim and sim["implied_iroas"] is not None

    cal = svc.calibrate_with_geolift("search", t_start=20, t_end=24, lift_hat=-50.0, lift_se=60.0, multiplier=0.0)
    assert cal["anchor"]["trust_tier"] == "LOW_NOISY_WARNING"
    assert cal["total_active_anchors"] == 1

    opt = svc.optimize_budget(t_start=30, t_end=34, min_mult=0.5, max_mult=1.5)
    assert len(opt["allocations"]) == 2
    assert opt["active_anchors"] == 1
