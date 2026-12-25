"""End-to-end Tier 3 Benchmark: Real weekly baseline + injected ground-truth media response.

Compares zero-shot MarketCausal-PFN against a regularized Ridge+Adstock baseline across
cold-start (26w), 1-year (52w), and 3-year (156w) horizons, with separate breakdowns for
endogenous vs. non-endogenous channels and optional experimental anchor calibration.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from marketcausal_pfn.eval.datasets import load_mmm_stan_proxy
from marketcausal_pfn.eval.rct_confound_bench import empirical_coverage
from marketcausal_pfn.eval.semi_synthetic_bench import build_semi_synthetic_case, true_case_lift
from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.transforms import apply_adstock


def _ridge_adstock_predict_lift(
    y_obs: np.ndarray,
    spend: np.ndarray,
    channel_idx: int,
    t_start: int,
    t_end: int,
    multiplier: float,
    decay: float = 0.4,
    alpha: float = 10.0,
    max_lag: int = 8,
) -> float:
    """Fast regularized Ridge + fixed geometric adstock baseline (no MCMC required)."""
    t, c = spend.shape
    lags = np.arange(max_lag, dtype=np.float64)
    w = np.power(decay, lags)
    w /= w.sum()

    # Design matrix: intercept + linear trend + adstocked normalized spend
    x_ad = np.column_stack([apply_adstock(spend[:, k], w) for k in range(c)]).astype(np.float64)
    scales = np.maximum(np.std(x_ad, axis=0), 1e-6)
    x_norm = x_ad / scales

    t_norm = np.linspace(-1.0, 1.0, t, dtype=np.float64)[:, None]
    design = np.hstack([np.ones((t, 1), dtype=np.float64), t_norm, x_norm])

    # Ridge penalty excludes intercept
    reg = np.eye(design.shape[1], dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + reg, design.T @ y_obs.astype(np.float64))
    ch_betas = beta[2:] / scales

    eval_end = min(t, t_end + max_lag)
    cf_col = spend[:, channel_idx].copy()
    cf_col[t_start:t_end] *= float(multiplier)
    cf_ad = apply_adstock(cf_col, w).astype(np.float64)
    delta_ad = cf_ad[t_start:eval_end] - x_ad[t_start:eval_end, channel_idx]
    return float(ch_betas[channel_idx] * np.sum(delta_ad))


def _metrics_summary(
    pred: np.ndarray,
    true: np.ndarray,
    delta_spend: np.ndarray,
    lo50: np.ndarray | None = None,
    hi50: np.ndarray | None = None,
    lo90: np.ndarray | None = None,
    hi90: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute robust lift & iROAS metrics without exploding on near-zero null channels."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    d_sp = np.asarray(delta_spend, dtype=np.float64)

    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2)) + 1e-8
    r2 = float(1.0 - ss_res / ss_tot)
    corr = float(np.corrcoef(true, pred)[0, 1]) if np.std(pred) > 1e-8 and np.std(true) > 1e-8 else 0.0

    nz = (np.abs(true) > 1e-3) & (np.abs(d_sp) > 1e-3)
    if nz.any():
        true_iroas = true[nz] / d_sp[nz]
        pred_iroas = pred[nz] / d_sp[nz]
        ape = np.abs(pred_iroas - true_iroas) / np.maximum(np.abs(true_iroas), 1e-3)
        med_ape = float(np.median(ape))
        mean_ape = float(np.mean(np.minimum(ape, 5.0)))  # capped at 500% to resist outliers
        sign_acc = float(np.mean(np.sign(pred[nz]) == np.sign(true[nz])))
    else:
        med_ape, mean_ape, sign_acc = 0.0, 0.0, 0.0

    out = {
        "r2": r2,
        "pearson_r": corr,
        "iroas_median_ape": med_ape,
        "iroas_capped_mape": mean_ape,
        "sign_acc": sign_acc,
        "mae": float(np.mean(np.abs(pred - true))),
    }
    if lo50 is not None and hi50 is not None:
        out["cov50"] = empirical_coverage(true, lo50, hi50)
    if lo90 is not None and hi90 is not None:
        out["cov90"] = empirical_coverage(true, lo90, hi90)
    return out


def run_tier3_benchmark(
    checkpoint_path: str | Path,
    real_baseline: np.ndarray,
    config_path: str | Path = "configs/prior_v2_realistic.yaml",
    horizons: tuple[int, ...] = (26, 52, 156),
    cases_per_horizon: int = 8,
    num_channels: int = 4,
    seed: int = 2026,
    device: str = "cpu",
) -> dict[str, object]:
    """Run the Tier 3 semi-synthetic real-baseline benchmark across horizons."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MarketCausalPFN(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    wrapper = MarketCausalPFNInference(model, device=device)

    prior_cfg = PriorConfig.from_yaml(config_path)
    base_full = np.asarray(real_baseline, dtype=np.float32)
    rng = np.random.default_rng(seed)

    results_by_horizon: dict[str, object] = {}
    for horizon in horizons:
        if horizon > len(base_full):
            continue
        pfn_preds, ridge_preds, trues, d_spends = [], [], [], []
        lo50s, hi50s, lo90s, hi90s = [], [], [], []
        is_endo_flags = []
        pfn_anc_preds, pfn_unanc_preds, anc_trues, anc_ds = [], [], [], []
        latencies_ms = []

        max_offset = max(0, len(base_full) - horizon)
        for i in range(cases_per_horizon):
            offset = (i * 17) % (max_offset + 1) if max_offset > 0 else 0
            base_slice = base_full[offset : offset + horizon]
            case = build_semi_synthetic_case(
                real_baseline=base_slice,
                num_channels=num_channels,
                horizon_weeks=horizon,
                seed=seed + horizon * 100 + i,
                cfg=prior_cfg,
            )
            media = {f"ch_{k}": case.spend[:, k] for k in range(num_channels)}

            t0 = time.perf_counter()
            wrapper.fit_arrays(y=case.y_obs, media=media)

            queries: list[tuple[str, int, int, float]] = []
            q_meta: list[tuple[int, int, int, float, float, float]] = []
            for ch in range(num_channels):
                win_len = min(4, max(1, horizon // 6))
                nz = np.where(case.spend[:, ch] > 1e-4)[0]
                center = int(rng.choice(nz)) if nz.size > 0 else horizon // 2
                ts = max(0, min(center - win_len // 2, horizon - win_len))
                te = min(horizon, ts + win_len)
                for mult in (0.0, 1.5):
                    true_l = true_case_lift(case, ch, ts, te, mult)
                    d_sp = float((mult - 1.0) * np.sum(case.spend[ts:te, ch]))
                    queries.append((f"ch_{ch}", ts, te, mult))
                    q_meta.append((ch, ts, te, mult, true_l, d_sp))

            ests = wrapper.do_batch(queries)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            for est, (ch, ts, te, mult, true_l, d_sp) in zip(ests, q_meta):
                ridge_l = _ridge_adstock_predict_lift(case.y_obs, case.spend, ch, ts, te, mult)
                pfn_preds.append(est.mean_lift)
                ridge_preds.append(ridge_l)
                trues.append(true_l)
                d_spends.append(d_sp)
                lo50s.append(est.ci50[0])
                hi50s.append(est.ci50[1])
                lo90s.append(est.ci90[0])
                hi90s.append(est.ci90[1])
                is_endo_flags.append(ch == case.endogenous_channel_idx)

            # Anchor calibration check: inject 1 noisy geo-lift anchor on endogenous channel
            endo = case.endogenous_channel_idx
            a_win = min(4, max(1, horizon // 6))
            a_ts = max(0, horizon // 4)
            a_te = min(horizon, a_ts + a_win)
            a_true = true_case_lift(case, endo, a_ts, a_te, 0.0)
            a_se = max(abs(a_true) * 0.10, 1.0)
            a_hat = float(rng.normal(a_true, a_se))
            wrapper.add_anchor(f"ch_{endo}", a_ts, a_te, lift_hat=a_hat, lift_se=a_se, multiplier=0.0)
            anc_ests = wrapper.do_batch(queries)
            for est_a, est_u, (ch, _, _, _, true_l, d_sp) in zip(anc_ests, ests, q_meta):
                if ch == endo:
                    pfn_anc_preds.append(est_a.mean_lift)
                    pfn_unanc_preds.append(est_u.mean_lift)
                    anc_trues.append(true_l)
                    anc_ds.append(d_sp)

        pfn_arr = np.asarray(pfn_preds)
        ridge_arr = np.asarray(ridge_preds)
        true_arr = np.asarray(trues)
        dsp_arr = np.asarray(d_spends)
        endo_mask = np.asarray(is_endo_flags, dtype=bool)

        pfn_metrics = _metrics_summary(
            pfn_arr, true_arr, dsp_arr, np.asarray(lo50s), np.asarray(hi50s), np.asarray(lo90s), np.asarray(hi90s)
        )
        ridge_metrics = _metrics_summary(ridge_arr, true_arr, dsp_arr)
        endo_pfn = _metrics_summary(pfn_arr[endo_mask], true_arr[endo_mask], dsp_arr[endo_mask])
        nonendo_pfn = _metrics_summary(pfn_arr[~endo_mask], true_arr[~endo_mask], dsp_arr[~endo_mask])
        anc_mae_before = float(np.mean(np.abs(np.asarray(pfn_unanc_preds) - np.asarray(anc_trues))))
        anc_mae_after = float(np.mean(np.abs(np.asarray(pfn_anc_preds) - np.asarray(anc_trues))))

        results_by_horizon[f"{horizon}w"] = {
            "num_queries": int(len(trues)),
            "pfn": pfn_metrics,
            "ridge_adstock": ridge_metrics,
            "pfn_endogenous": endo_pfn,
            "pfn_non_endogenous": nonendo_pfn,
            "anchor_endo_mae_before": anc_mae_before,
            "anchor_endo_mae_after": anc_mae_after,
            "mean_latency_ms": float(np.mean(latencies_ms)),
        }

    return {
        "checkpoint": str(checkpoint_path),
        "step": int(ckpt.get("step", -1)),
        "prior_config": str(config_path),
        "horizons": results_by_horizon,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 real-baseline semi-synthetic benchmark.")
    parser.add_argument("checkpoint", type=str, help="Path to trained .pt checkpoint.")
    parser.add_argument("--baseline-csv", type=str, default="data/mmm_stan.csv")
    parser.add_argument("--baseline-col", type=str, default="sales")
    parser.add_argument("--prior-config", type=str, default="configs/prior_v2_realistic.yaml")
    parser.add_argument("--cases", type=int, default=8, help="Semi-synthetic cases per horizon.")
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--horizons", type=int, nargs="+", default=[26, 52, 156])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args(argv)

    df = load_mmm_stan_proxy(args.baseline_csv)
    baseline = df[args.baseline_col].cast(pl.Float64).to_numpy()
    report = run_tier3_benchmark(
        checkpoint_path=args.checkpoint,
        real_baseline=baseline,
        config_path=args.prior_config,
        horizons=tuple(args.horizons),
        cases_per_horizon=args.cases,
        num_channels=args.channels,
        seed=args.seed,
        device=args.device,
    )

    print(f"Tier 3 Benchmark | checkpoint={report['checkpoint']} (step={report['step']})")
    print(f"Baseline: {args.baseline_csv} ({len(baseline)} weeks, col={args.baseline_col})")
    for h_key, res in report["horizons"].items():  # type: ignore[union-attr]
        pm = res["pfn"]
        rm = res["ridge_adstock"]
        print(
            f"  [{h_key:>4s}] PFN   R2={pm['r2']:+.3f} r={pm['pearson_r']:.3f} "
            f"iROAS_MedAPE={pm['iroas_median_ape']*100:.1f}% sign={pm['sign_acc']*100:.1f}% "
            f"cov90={pm['cov90']*100:.1f}% lat={res['mean_latency_ms']:.1f}ms"
        )
        print(
            f"  [{h_key:>4s}] Ridge R2={rm['r2']:+.3f} r={rm['pearson_r']:.3f} "
            f"iROAS_MedAPE={rm['iroas_median_ape']*100:.1f}% sign={rm['sign_acc']*100:.1f}% | "
            f"Anchor Endo MAE: {res['anchor_endo_mae_before']:.1f} -> {res['anchor_endo_mae_after']:.1f}"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
