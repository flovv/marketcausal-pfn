"""Rigorous 4-chain tuned & experiment-calibrated PyMC-Marketing NUTS baselines.

Benchmarks:
  1. Zalando endogenous MMM (156w, 4 chains x 500 draws, target_accept=0.95):
     - Default weakly-informative priors
     - Domain-informative priors
     - Experiment-calibrated via add_lift_test_measurements() across matched
       noisy / moderate / precise / 2-test / conflicting geo-test conditions
  2. Multi-seed mmm_stan (26w / 52w / 156w x 3 seeds, 4 chains x 400 draws):
     - Default 4-chain vs. domain-informative 4-chain PyMC-Marketing NUTS

Reports convergence diagnostics (divergences, max R-hat, min bulk ESS) and
separates initial fit time from incremental experiment-updating time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from pymc_extras.prior import Prior
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, MMM


def _informative_model_config() -> dict[str, Prior]:
    """Domain-informed MMM priors preventing runaway ROAS under weak observational SNR."""
    return {
        "intercept": Prior("Normal", mu=0.0, sigma=1.0),
        "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=0.5)),
        "gamma_control": Prior("Normal", mu=0.0, sigma=1.0, dims="control"),
        "gamma_fourier": Prior("Laplace", mu=0.0, b=0.5, dims="fourier_mode"),
        "adstock_alpha": Prior("Beta", alpha=2.0, beta=4.0, dims="channel"),
        "saturation_lam": Prior("Gamma", alpha=3.0, beta=1.5, dims="channel"),
        "saturation_beta": Prior("HalfNormal", sigma=0.5, dims="channel"),
    }


def _extract_diagnostics(idata: az.InferenceData) -> dict[str, float | int]:
    divergences = int(idata.sample_stats["diverging"].sum().values)
    # Focus R-hat / ESS on core scalar & channel parameters (exclude deterministic date series)
    core_vars = [
        v
        for v in idata.posterior.data_vars
        if v in ("intercept", "intercept_contribution", "adstock_alpha", "saturation_lam", "saturation_beta", "y_sigma")
    ]
    rhat_ds = az.rhat(idata, var_names=core_vars or None)
    ess_ds = az.ess(idata, var_names=core_vars or None, method="bulk")
    max_rhat = max(float(np.nanmax(rhat_ds[v].values)) for v in rhat_ds.data_vars)
    min_ess = min(float(np.nanmin(ess_ds[v].values)) for v in ess_ds.data_vars)
    return {
        "divergences": divergences,
        "max_rhat": round(max_rhat, 4),
        "min_ess_bulk": round(min_ess, 1),
    }


def fit_zalando_variant(
    df: pd.DataFrame,
    name: str,
    use_informative: bool = False,
    lift_tests: list[dict[str, float | str]] | None = None,
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    seed: int = 42,
) -> dict[str, object]:
    df_fit = df.copy()
    df_fit["date"] = pd.date_range("2022-01-03", periods=len(df_fit), freq="W-MON")

    channels = ["pla_spend", "meta_spend", "tv_spend"]
    controls = ["observed_promotion_dummy", "observed_promotional_price_level"]

    kwargs: dict[str, object] = {}
    if use_informative:
        kwargs["model_config"] = _informative_model_config()

    mmm = MMM(
        date_column="date",
        channel_columns=channels,
        target_column="total_sales",
        control_columns=controls,
        adstock=GeometricAdstock(l_max=6),
        saturation=LogisticSaturation(),
        yearly_seasonality=3,
        **kwargs,
    )
    X = df_fit[["date", *channels, *controls]]
    y = df_fit["total_sales"]

    mmm.build_model(X=X, y=y)
    mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

    if lift_tests:
        df_lt = pd.DataFrame(lift_tests)
        mmm.add_lift_test_measurements(df_lt)

    t0 = time.perf_counter()
    mmm.fit(
        X=X,
        y=y,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=min(chains, 4),
        random_seed=seed,
        progressbar=False,
        target_accept=0.95,
    )
    elapsed_s = time.perf_counter() - t0
    diag = _extract_diagnostics(mmm.idata)

    contrib = mmm.idata.posterior["channel_contribution_original_scale"].sum(dim="date")
    ch_res: dict[str, object] = {}
    for ch in channels:
        key = ch.replace("_spend", "")
        spend_sum = float(df_fit[ch].sum())
        samples = contrib.sel(channel=ch).values.ravel() / spend_sum
        true_roas = float(df_fit[f"{key}_effect"].sum() / spend_sum)
        mean_roas = float(np.mean(samples))
        lo90, hi90 = float(np.percentile(samples, 5)), float(np.percentile(samples, 95))
        ape = abs(mean_roas - true_roas) / true_roas * 100.0
        ch_res[key] = {
            "true_roas": round(true_roas, 4),
            "est_roas": round(mean_roas, 4),
            "ci90_lo": round(lo90, 4),
            "ci90_hi": round(hi90, 4),
            "width": round(hi90 - lo90, 4),
            "ape_pct": round(ape, 2),
            "in_ci90": bool(lo90 <= true_roas <= hi90),
        }

    pla = ch_res["pla"]
    print(
        f"  [{name:28s}] PLA={pla['est_roas']:.2f}x [{pla['ci90_lo']:.2f}, {pla['ci90_hi']:.2f}] "
        f"(w={pla['width']:.2f}, APE={pla['ape_pct']:5.1f}%, in90={pla['in_ci90']}) | "
        f"TV={ch_res['tv']['est_roas']:.2f}x Meta={ch_res['meta']['est_roas']:.2f}x | "
        f"div={diag['divergences']} rhat={diag['max_rhat']:.3f} ess={diag['min_ess_bulk']:.0f} t={elapsed_s:.1f}s"
    )
    return {
        "name": name,
        "chains": chains,
        "draws": draws,
        "tune": tune,
        "informative_priors": use_informative,
        "num_lift_tests": len(lift_tests or []),
        "runtime_seconds": round(elapsed_s, 2),
        "diagnostics": diag,
        "channels": ch_res,
    }


def run_zalando_suite(draws: int = 500, tune: int = 500, chains: int = 4) -> list[dict[str, object]]:
    df = pd.read_csv("data/zalando_synthetic_mmm.csv")
    pla = df["pla_spend"].to_numpy(dtype=np.float64)
    # Exact 4-week windows matching Zalando ablation (t=54..58 and t=104..108)
    x1 = float(pla[54:58].mean())
    x2 = float(pla[104:108].mean())

    # Weekly go-dark lift tests (same SNR as 4-week total tests: delta_y/4 and SE/4)
    lt_noisy = [{"channel": "pla_spend", "x": x1, "delta_x": -x1, "delta_y": -4.20 * x1, "sigma": 1500.0 / 4.0}]
    lt_mod = [{"channel": "pla_spend", "x": x1, "delta_x": -x1, "delta_y": -4.20 * x1, "sigma": 400.0 / 4.0}]
    lt_prec = [{"channel": "pla_spend", "x": x1, "delta_x": -x1, "delta_y": -4.20 * x1, "sigma": 110.0 / 4.0}]
    lt_two = [
        {"channel": "pla_spend", "x": x1, "delta_x": -x1, "delta_y": -4.20 * x1, "sigma": 110.0 / 4.0},
        {"channel": "pla_spend", "x": x2, "delta_x": -x2, "delta_y": -4.20 * x2, "sigma": 110.0 / 4.0},
    ]
    lt_conf = [
        {"channel": "pla_spend", "x": x1, "delta_x": -x1, "delta_y": -4.20 * x1, "sigma": 110.0 / 4.0},
        {"channel": "pla_spend", "x": x2, "delta_x": -x2, "delta_y": 0.0, "sigma": 110.0 / 4.0},
    ]

    specs = [
        ("Default 4x500 (unanchored)", False, None),
        ("Informative 4x500 (unanc)", True, None),
        ("Calibrated +1 noisy (1500K)", True, lt_noisy),
        ("Calibrated +1 mod (400K)", True, lt_mod),
        ("Calibrated +1 precise (110K)", True, lt_prec),
        ("Calibrated +2 indep (110K)", True, lt_two),
        ("Calibrated conflicting", True, lt_conf),
    ]
    print("=== Zalando 4-Chain Tuned & Experiment-Calibrated PyMC-Marketing Suite ===")
    return [
        fit_zalando_variant(df, name, use_inf, lts, draws=draws, tune=tune, chains=chains, seed=42)
        for name, use_inf, lts in specs
    ]


def run_tier3_multiseed(
    seeds: tuple[int, ...] = (42, 43, 44),
    draws: int = 400,
    tune: int = 400,
    chains: int = 4,
) -> dict[str, object]:
    from marketcausal_pfn.eval.datasets import load_mmm_stan_proxy
    from marketcausal_pfn.eval.semi_synthetic_bench import build_semi_synthetic_case, true_case_lift
    from marketcausal_pfn.scm_prior.config import PriorConfig

    df_base = load_mmm_stan_proxy("data/mmm_stan.csv")
    base_y = df_base["sales"].to_numpy().astype(np.float32)
    cfg = PriorConfig.from_yaml("configs/prior_v2_realistic.yaml")

    print(f"\n=== Multi-Seed 4-Chain PyMC-Marketing on mmm_stan (seeds={list(seeds)}) ===")
    summary: dict[str, object] = {}

    for mode_name, use_inf in [("default_4ch", False), ("informative_4ch", True)]:
        mode_res: dict[str, object] = {}
        for horizon in (26, 52, 156):
            per_seed = []
            for seed in seeds:
                case = build_semi_synthetic_case(base_y, num_channels=6, horizon_weeks=horizon, seed=seed, cfg=cfg)
                channels = [f"ch_{k}" for k in range(case.spend.shape[1])]
                df_dict: dict[str, object] = {
                    "date": pd.date_range("2020-01-06", periods=len(case.y_obs), freq="W-MON"),
                    "sales": case.y_obs,
                }
                for k, name in enumerate(channels):
                    df_dict[name] = case.spend[:, k]
                df_fit = pd.DataFrame(df_dict)

                kwargs: dict[str, object] = {}
                if use_inf:
                    mc = _informative_model_config()
                    mc.pop("gamma_control", None)
                    kwargs["model_config"] = mc

                mmm = MMM(
                    date_column="date",
                    channel_columns=channels,
                    target_column="sales",
                    adstock=GeometricAdstock(l_max=6),
                    saturation=LogisticSaturation(),
                    yearly_seasonality=2 if horizon >= 52 else 1,
                    **kwargs,
                )
                X = df_fit[["date", *channels]]
                y = df_fit["sales"]
                mmm.build_model(X=X, y=y)
                mmm.add_original_scale_contribution_variable(var=["channel_contribution"])

                t0 = time.perf_counter()
                mmm.fit(
                    X=X,
                    y=y,
                    draws=draws,
                    tune=tune,
                    chains=chains,
                    cores=min(chains, 4),
                    random_seed=seed,
                    progressbar=False,
                    target_accept=0.95,
                )
                elapsed_s = time.perf_counter() - t0
                diag = _extract_diagnostics(mmm.idata)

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

                per_seed.append(
                    {
                        "seed": seed,
                        "iroas_median_ape": float(np.median(apes)) if apes else float("nan"),
                        "cov90": float(np.mean(covs)) if covs else float("nan"),
                        "sign_acc": float(np.mean(signs)) if signs else float("nan"),
                        "runtime_seconds": round(elapsed_s, 2),
                        **diag,
                    }
                )

            med_apes = [r["iroas_median_ape"] for r in per_seed]
            covs_all = [r["cov90"] for r in per_seed]
            rts = [r["runtime_seconds"] for r in per_seed]
            divs = sum(int(r["divergences"]) for r in per_seed)
            max_rh = max(float(r["max_rhat"]) for r in per_seed)
            agg = {
                "mean_iroas_medape": round(float(np.mean(med_apes)), 4),
                "std_iroas_medape": round(float(np.std(med_apes)), 4),
                "mean_cov90": round(float(np.mean(covs_all)), 4),
                "mean_runtime_seconds": round(float(np.mean(rts)), 2),
                "total_divergences": divs,
                "max_rhat": round(max_rh, 4),
                "seeds": per_seed,
            }
            mode_res[f"{horizon}w"] = agg
            print(
                f"  [{mode_name:15s} {horizon:3d}w] MedAPE={agg['mean_iroas_medape']*100:6.1f}% ± {agg['std_iroas_medape']*100:5.1f}% | "
                f"cov90={agg['mean_cov90']*100:4.1f}% | div={divs} rhat={max_rh:.3f} | t={agg['mean_runtime_seconds']:.1f}s"
            )
        summary[mode_name] = mode_res
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zalando", "tier3", "all"], default="all")
    parser.add_argument("--json-out", default="checkpoints/pymc_calibrated_4ch.json")
    args = parser.parse_args()

    out_path = Path(args.json_out)
    out: dict[str, object] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if args.mode in ("zalando", "all"):
        out["zalando"] = run_zalando_suite(draws=500, tune=500, chains=4)
    if args.mode in ("tier3", "all"):
        out["tier3"] = run_tier3_multiseed(seeds=(42, 43, 44), draws=400, tune=400, chains=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
