"""Checkpoint evaluation CLI (`marketcausal-eval`) tracking all acceptance diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from marketcausal_pfn.eval.rct_confound_bench import empirical_coverage
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.generator import SyntheticSCMGenerator


def evaluate_regime(
    model: MarketCausalPFN,
    untrained: MarketCausalPFN,
    cfg: PriorConfig,
    num_batches: int = 16,
    batch_size: int = 4,
    seed: int = 9999,
) -> dict[str, float]:
    """Evaluate NLL, R^2, Pearson r, sign accuracy, coverage, and latency on one prior regime."""
    gen = SyntheticSCMGenerator(cfg, seed=seed)
    nlls, nlls_base, latencies = [], [], []
    preds, trues, lo50s, hi50s, lo90s, hi90s = [], [], [], [], [], []

    device = next(model.parameters()).device
    with torch.no_grad():
        for _ in range(num_batches):
            batch = gen.sample_batch(batch_size).to(device)
            t0 = time.perf_counter()
            logits = model.forward_batch(batch)
            latencies.append((time.perf_counter() - t0) / batch_size * 1000.0)
            logits_base = untrained.forward_batch(batch)

            nlls.append(float(model.head.nll_loss(logits, batch.targets).item()))
            nlls_base.append(float(untrained.head.nll_loss(logits_base, batch.targets).item()))

            mean = model.head.mean(logits).cpu().numpy().ravel()
            lo50, hi50 = model.head.credible_interval(logits, level=0.50)
            lo90, hi90 = model.head.credible_interval(logits, level=0.90)
            preds.append(mean)
            trues.append(batch.targets.cpu().numpy().ravel())
            lo50s.append(lo50.cpu().numpy().ravel())
            hi50s.append(hi50.cpu().numpy().ravel())
            lo90s.append(lo90.cpu().numpy().ravel())
            hi90s.append(hi90.cpu().numpy().ravel())

    y_p = np.concatenate(preds)
    y_t = np.concatenate(trues)
    l50, h50 = np.concatenate(lo50s), np.concatenate(hi50s)
    l90, h90 = np.concatenate(lo90s), np.concatenate(hi90s)

    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2)) + 1e-8
    r2 = float(1.0 - ss_res / ss_tot)
    corr = float(np.corrcoef(y_t, y_p)[0, 1]) if np.std(y_p) > 1e-8 and np.std(y_t) > 1e-8 else 0.0
    nz = np.abs(y_t) > 1e-4
    sign_acc = float(np.mean(np.sign(y_p[nz]) == np.sign(y_t[nz]))) if nz.any() else 0.0

    return {
        "nll": float(np.mean(nlls)),
        "untrained_nll": float(np.mean(nlls_base)),
        "r2": r2,
        "pearson_r": corr,
        "sign_acc": sign_acc,
        "cov50": empirical_coverage(y_t, l50, h50),
        "cov90": empirical_coverage(y_t, l90, h90),
        "latency_ms_per_brand": float(np.mean(latencies)),
    }


def evaluate_anchor_shift(
    model: MarketCausalPFN,
    cfg: PriorConfig,
    num_batches: int = 16,
    batch_size: int = 4,
    seed: int = 1234,
) -> float:
    """Measure mean |posterior shift| on channel 1 when swapping a strong +3.0 vs -0.5 anchor."""
    device = next(model.parameters()).device
    gen = SyntheticSCMGenerator(cfg, seed=seed)
    shifts: list[float] = []
    with torch.no_grad():
        for _ in range(num_batches):
            b = gen.sample_batch(batch_size).to(device)
            anc_hi = torch.zeros((batch_size, 2, 6), device=device)
            anc_lo = torch.zeros((batch_size, 2, 6), device=device)
            anc_mask = torch.zeros((batch_size, 2), dtype=torch.bool, device=device)
            anc_mask[:, 0] = True
            anc_hi[:, 0] = torch.tensor([1.0, 0.2, 0.4, 2.0, 0.8, 0.05], device=device)
            anc_lo[:, 0] = torch.tensor([1.0, 0.2, 0.4, 2.0, -0.2, 0.05], device=device)

            logits_hi = model(b.x_obs, b.x_mask, b.t_mask, b.v_type, b.queries, anc_hi, anc_mask)
            logits_lo = model(b.x_obs, b.x_mask, b.t_mask, b.v_type, b.queries, anc_lo, anc_mask)
            mean_hi = model.head.mean(logits_hi)
            mean_lo = model.head.mean(logits_lo)

            is_ch1 = b.queries[:, :, 0] == 1
            if is_ch1.any():
                shifts.append(float((mean_hi[is_ch1] - mean_lo[is_ch1]).abs().mean().item()))
    return float(np.mean(shifts)) if shifts else 0.0


def evaluate_collinearity_widths(
    model: MarketCausalPFN,
    corrs: tuple[float, ...] = (0.0, 0.5, 0.9),
    num_batches: int = 16,
    batch_size: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    """Measure mean 90% credible interval width as cross-channel collinearity rises."""
    device = next(model.parameters()).device
    out: dict[str, float] = {}
    with torch.no_grad():
        for rho in corrs:
            cfg = PriorConfig(
                time_steps_min=78,
                time_steps_max=78,
                num_channels_min=4,
                num_channels_max=4,
                num_controls_min=0,
                num_controls_max=0,
                cross_channel_corr_strength=rho,
                endogeneity_enabled=False,
                pulsing_channel_prob=0.2,
            )
            gen = SyntheticSCMGenerator(cfg, seed=seed)
            widths = []
            for _ in range(num_batches):
                b = gen.sample_batch(batch_size).to(device)
                logits = model.forward_batch(b)
                lo, hi = model.head.credible_interval(logits, level=0.90)
                widths.append(float((hi - lo).mean().item()))
            out[f"rho_{rho:.1f}"] = float(np.mean(widths))
    return out


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    config_dir: str | Path = "configs",
    num_batches: int = 16,
    batch_size: int = 4,
    device: str = "cpu",
) -> dict[str, object]:
    """Run the full diagnostic suite on a saved MarketCausal-PFN checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MarketCausalPFN(mcfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    untrained = MarketCausalPFN(mcfg).to(device)
    untrained.eval()

    regimes: dict[str, dict[str, float]] = {}
    regime_names = ["prior_v1_clean", "prior_v2_realistic", "prior_v3_adversarial"]
    for extra in ("prior_brand_kpi", "prior_retail_promo"):
        if (Path(config_dir) / f"{extra}.yaml").exists():
            regime_names.append(extra)
    for name in regime_names:
        cfg = PriorConfig.from_yaml(Path(config_dir) / f"{name}.yaml")
        regimes[name] = evaluate_regime(model, untrained, cfg, num_batches=num_batches, batch_size=batch_size)

    v2_cfg = PriorConfig.from_yaml(Path(config_dir) / "prior_v2_realistic.yaml")
    anchor_shift = evaluate_anchor_shift(model, v2_cfg, num_batches=num_batches, batch_size=batch_size)
    collin_widths = evaluate_collinearity_widths(model, num_batches=num_batches, batch_size=batch_size)

    return {
        "checkpoint": str(checkpoint_path),
        "step": int(ckpt.get("step", -1)),
        "num_parameters": model.num_parameters(),
        "regimes": regimes,
        "anchor_shift_iqr": anchor_shift,
        "collinearity_ci90_width": collin_widths,
        "collinearity_widening_delta": collin_widths["rho_0.9"] - collin_widths["rho_0.0"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a MarketCausal-PFN checkpoint.")
    parser.add_argument("checkpoint", type=str, help="Path to .pt checkpoint file.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save JSON report.")
    args = parser.parse_args(argv)

    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        config_dir=args.config_dir,
        num_batches=args.batches,
        batch_size=args.batch_size,
        device=args.device,
    )

    print(f"Checkpoint: {report['checkpoint']} (step={report['step']}, params={report['num_parameters']:,})")
    for name, m in report["regimes"].items():  # type: ignore[union-attr]
        print(
            f"  {name:22s} | NLL={m['nll']:+.3f} (init={m['untrained_nll']:+.3f}) "
            f"| R2={m['r2']:+.3f} | r={m['pearson_r']:.3f} | sign={m['sign_acc']*100:.1f}% "
            f"| cov50={m['cov50']*100:.1f}% | cov90={m['cov90']*100:.1f}% | lat={m['latency_ms_per_brand']:.1f}ms"
        )
    print(f"  anchor_shift (|hi-lo|): {report['anchor_shift_iqr']:.4f} IQR units")
    print(
        f"  collinearity CI90 width: {report['collinearity_ci90_width']} "
        f"(delta rho 0.9-0.0 = {report['collinearity_widening_delta']:+.4f})"
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
