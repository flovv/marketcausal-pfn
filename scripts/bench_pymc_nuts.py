"""Reproducible PyMC-Marketing (NUTS MCMC) baseline benchmark on Zalando & mmm_stan.

Usage:
  .venv/bin/python scripts/bench_pymc_nuts.py --mode zalando
  .venv/bin/python scripts/bench_pymc_nuts.py --mode tier3
  .venv/bin/python scripts/bench_pymc_nuts.py --mode all
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, MMM


def _fit_pymc_zalando(
    df: pd.DataFrame,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    seed: int = 42,
) -> dict[str, object]:
    """Fit standard PyMC-Marketing MMM (NUTS) on Zalando observed columns."""
    df_fit = df.copy()
    # Synthetic weekly Monday dates for PyMC-Marketing date_column requirement
    df_fit["date"] = pd.date_range("2022-01-03", periods=len(df_fit), freq="W-MON")

    channels = ["pla_spend", "meta_spend", "tv_spend"]
    controls = ["observed_promotion_dummy", "observed_promotional_price_level"]

    mmm = MMM(
        date_column="date",
        channel_columns=channels,
        target_column="total_sales",
        control_columns=controls,
        adstock=GeometricAdstock(l_max=6),
        saturation=LogisticSaturation(),
        yearly_seasonality=3,
    )
    X = df_fit[["date", *channels, *controls]]
    y = df_fit["total_sales"]

    mmm.build_model(X=X, y=y)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    t0 = time.perf_counter()
    mmm.fit(
        X=X,
        y=y,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=chains,
        random_seed=seed,
        progressbar=False,
        target_accept=0.9,
    )
    elapsed_s = time.perf_counter() - t0

    contrib = mmm.idata.posterior["channel_contribution_original_scale"]
    # dims: (chain, draw, date, channel) -> sum over date for total contribution
    total_contrib = contrib.sum(dim="date")

    results: dict[str, object] = {
        "model": f"pymc-marketing NUTS ({chains}x{draws}, tune={tune})",
        "runtime_seconds": round(elapsed_s, 2),
        "channels": {},
    }
    for ch in channels:
        key = ch.replace("_spend", "")
        spend_sum = float(df_fit[ch].sum())
        samples = total_contrib.sel(channel=ch).values.ravel() / spend_sum
        true_roas = float(df_fit[f"{key}_effect"].sum() / spend_sum)
        mean_roas = float(np.mean(samples))
        lo90, hi90 = float(np.percentile(samples, 5)), float(np.percentile(samples, 95))
        results["channels"][key] = {
            "true_roas": round(true_roas, 4),
            "est_roas": round(mean_roas, 4),
            "ci90_lo": round(lo90, 4),
            "ci90_hi": round(hi90, 4),
            "in_ci90": bool(lo90 <= true_roas <= hi90),
        }
        print(
            f"  [PyMC] {key.upper():4s} | True={true_roas:.2f}x | "
            f"Est={mean_roas:.2f}x (90% CI: [{lo90:.2f}x, {hi90:.2f}x]) | "
            f"in_CI90={lo90 <= true_roas <= hi90}"
        )
    print(f"  [PyMC] Zalando fit completed in {elapsed_s:.1f}s")
    return results


def _fit_pymc_tier3_horizon(
    baseline_csv: str,
    horizon: int,
    draws: int = 300,
    tune: int = 300,
    chains: int = 2,
    seed: int = 42,
) -> dict[str, object]:
    """Compare PyMC-Marketing NUTS on the exact same semi-synthetic mmm_stan baseline."""
    from marketcausal_pfn.eval.datasets import load_mmm_stan_proxy
    from marketcausal_pfn.eval.semi_synthetic_bench import build_semi_synthetic_case, true_case_lift
    from marketcausal_pfn.scm_prior.config import PriorConfig

    df_base = load_mmm_stan_proxy(baseline_csv)
    base_y = df_base["sales"].to_numpy().astype(np.float32)
    cfg = PriorConfig.from_yaml("configs/prior_v2_realistic.yaml")
    case = build_semi_synthetic_case(base_y, num_channels=6, horizon_weeks=horizon, seed=seed, cfg=cfg)

    channels = [f"ch_{k}" for k in range(case.spend.shape[1])]
    df_dict: dict[str, object] = {
        "date": pd.date_range("2020-01-06", periods=len(case.y_obs), freq="W-MON"),
        "sales": case.y_obs,
    }
    for k, name in enumerate(channels):
        df_dict[name] = case.spend[:, k]
    df_fit = pd.DataFrame(df_dict)

    mmm = MMM(
        date_column="date",
        channel_columns=channels,
        target_column="sales",
        adstock=GeometricAdstock(l_max=6),
        saturation=LogisticSaturation(),
        yearly_seasonality=2 if horizon >= 52 else 1,
    )
    mmm.build_model(X=df_fit[["date", *channels]], y=df_fit["sales"])
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    t0 = time.perf_counter()
    mmm.fit(
        X=df_fit[["date", *channels]],
        y=df_fit["sales"],
        draws=draws,
        tune=tune,
        chains=chains,
        cores=chains,
        random_seed=seed,
        progressbar=False,
        target_accept=0.9,
    )
    elapsed_s = time.perf_counter() - t0

    contrib = mmm.idata.posterior["channel_contribution_original_scale"]
    apes, covs, signs = [], [], []
    for k, name in enumerate(channels):
        spend_sum = float(case.spend[:, k].sum())
        if spend_sum <= 1e-6:
            continue
        true_contrib = -true_case_lift(case, channel_idx=k, t_start=0, t_end=len(case.y_obs), multiplier=0.0)
        if abs(true_contrib) < 1e-3 * float(np.median(case.y_obs)):
            continue
        samples = contrib.sel(channel=name).sum(dim="date").values.ravel()
        mean_est = float(np.mean(samples))
        lo90, hi90 = float(np.percentile(samples, 5)), float(np.percentile(samples, 95))
        true_iroas = true_contrib / spend_sum
        est_iroas = mean_est / spend_sum
        apes.append(abs(est_iroas - true_iroas) / max(abs(true_iroas), 1e-6))
        covs.append(float(lo90 <= true_contrib <= hi90))
        signs.append(float(np.sign(est_iroas) == np.sign(true_iroas)))

    res = {
        "horizon_weeks": horizon,
        "runtime_seconds": round(elapsed_s, 2),
        "iroas_median_ape": round(float(np.median(apes)) if apes else float("nan"), 4),
        "sign_acc": round(float(np.mean(signs)) if signs else float("nan"), 4),
        "cov90": round(float(np.mean(covs)) if covs else float("nan"), 4),
        "num_eval_channels": len(apes),
    }
    print(
        f"  [PyMC {horizon:3d}w] iROAS_MedAPE={res['iroas_median_ape']*100:.1f}% | "
        f"sign={res['sign_acc']*100:.1f}% | cov90={res['cov90']*100:.1f}% | "
        f"runtime={elapsed_s:.1f}s"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zalando", "tier3", "all"], default="all")
    parser.add_argument("--json-out", default="checkpoints/pymc_nuts_baseline.json")
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--tune", type=int, default=400)
    parser.add_argument("--chains", type=int, default=2)
    args = parser.parse_args()

    out: dict[str, object] = {}
    if args.mode in ("zalando", "all"):
        print("=== PyMC-Marketing NUTS on Zalando (156w) ===")
        df = pd.read_csv("data/zalando_synthetic_mmm.csv")
        out["zalando"] = _fit_pymc_zalando(df, draws=args.draws, tune=args.tune, chains=args.chains)

    if args.mode in ("tier3", "all"):
        print("\n=== PyMC-Marketing NUTS on mmm_stan (26w / 52w / 156w) ===")
        out["tier3"] = {}
        for h in (26, 52, 156):
            out["tier3"][f"{h}w"] = _fit_pymc_tier3_horizon(
                "data/mmm_stan.csv",
                horizon=h,
                draws=min(args.draws, 300),
                tune=min(args.tune, 300),
                chains=args.chains,
            )

    p = Path(args.json_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved PyMC-Marketing baseline JSON to {p}")


if __name__ == "__main__":
    main()
