"""Unit tests for curriculum scheduling and synthetic training loop."""

from __future__ import annotations

from pathlib import Path

from marketcausal_pfn.training.curriculum import PriorCurriculum
from marketcausal_pfn.training.train import TrainConfig, train

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_curriculum_stage_transitions() -> None:
    cur = PriorCurriculum.default_from_dir(CONFIG_DIR)
    assert cur.config_for_step(0, 100).name == "prior_v1_clean"
    assert cur.config_for_step(19, 100).name == "prior_v1_clean"
    assert cur.config_for_step(20, 100).name == "prior_v2_realistic"
    assert cur.config_for_step(69, 100).name == "prior_v2_realistic"
    assert cur.config_for_step(70, 100).name == "prior_v3_adversarial"
    assert cur.config_for_step(99, 100).name == "prior_v3_adversarial"


def test_tiny_cpu_training_loop(tmp_path: Path) -> None:
    cfg = TrainConfig(
        total_steps=3,
        batch_size=2,
        warmup_steps=1,
        log_every=1,
        save_every=0,
        config_dir=str(CONFIG_DIR),
        output_dir=str(tmp_path / "ckpt"),
        seed=7,
        device="cpu",
        use_bf16=False,
        tiny=True,
    )
    import math
    metrics = train(cfg)
    assert math.isfinite(metrics["final_loss"])
    assert (tmp_path / "ckpt" / "marketcausal_latest.pt").exists()


def test_replay_mixing_and_multiworker_loader() -> None:
    import numpy as np
    from marketcausal_pfn.training.loader import MultiWorkerBatchLoader

    cur = PriorCurriculum.default_from_dir(CONFIG_DIR, replay=True)
    rng = np.random.default_rng(0)
    names = {cur.sample_config_for_step(85, 100, rng).name for _ in range(120)}
    # Phase 3 replay must include adversarial sales, earlier stages, and Brand KPI worlds
    assert "prior_v3_adversarial" in names
    assert "prior_brand_kpi" in names
    assert len(names) >= 3

    cfg_dict = cur.config_for_step(0, 100).to_dict()
    with MultiWorkerBatchLoader(batch_size=2, num_workers=2, prefetch_factor=1, base_seed=10) as loader:
        batches = list(loader.iter_batches([cfg_dict, cfg_dict]))
    assert len(batches) == 2
    assert batches[0].x_obs.shape[0] == 2


def test_eval_cli_report(tmp_path: Path) -> None:
    from marketcausal_pfn.eval.cli import evaluate_checkpoint

    ckpt_dir = tmp_path / "ckpt"
    cfg = TrainConfig(
        total_steps=1,
        batch_size=2,
        warmup_steps=1,
        log_every=1,
        save_every=0,
        config_dir=str(CONFIG_DIR),
        output_dir=str(ckpt_dir),
        seed=3,
        device="cpu",
        use_bf16=False,
        tiny=True,
    )
    train(cfg)
    report = evaluate_checkpoint(ckpt_dir / "marketcausal_latest.pt", config_dir=CONFIG_DIR, num_batches=2, batch_size=2)
    assert "anchor_shift_iqr" in report
    assert "collinearity_ci90_width" in report
    assert "prior_v1_clean" in report["regimes"]


def test_resume_from_checkpoint(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    cfg1 = TrainConfig(
        total_steps=2,
        batch_size=2,
        warmup_steps=1,
        log_every=1,
        save_every=0,
        config_dir=str(CONFIG_DIR),
        output_dir=str(ckpt_dir),
        seed=11,
        device="cpu",
        precision="fp32",
        tiny=True,
    )
    train(cfg1)
    latest = ckpt_dir / "marketcausal_latest.pt"
    assert latest.exists()

    cfg2 = TrainConfig(
        total_steps=4,
        batch_size=2,
        warmup_steps=1,
        log_every=1,
        save_every=0,
        config_dir=str(CONFIG_DIR),
        output_dir=str(ckpt_dir),
        seed=11,
        device="cpu",
        precision="fp32",
        resume=str(latest),
        tiny=True,
    )
    metrics2 = train(cfg2)
    assert metrics2["num_parameters"] > 0
    import torch
    saved = torch.load(latest, map_location="cpu", weights_only=False)
    assert saved["step"] == 4
