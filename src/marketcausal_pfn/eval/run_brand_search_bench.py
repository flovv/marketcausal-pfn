"""Brand-Search Confounding & Collinearity Stress Test (`marketcausal-brand-bench`).

Constructs a realistic MMM trap on top of real weekly retail sales (`mmm_stan`):
  - 3 genuine media channels (including pulsing upper-funnel TV/Social)
  - 1 demand-harvesting Brand Search channel with high sales correlation (r ~ 0.70-0.90)
    but EXACT ZERO true incrementality (beta = 0).

Compares Ridge+Adstock vs. MarketCausal-PFN (unanchored) vs. MarketCausal-PFN (anchored
with 1 Brand-Search holdout test) on:
  1. Spurious Brand-Search iROAS / lift hallucination (lower is better; truth = 0)
  2. Upper-funnel credit theft (recovery of true non-brand channel lifts)
  3. 90% CI coverage of zero on Brand Search & collinearity CI widening.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from marketcausal_pfn.eval.datasets import load_mmm_stan_proxy
from marketcausal_pfn.eval.rct_confound_bench import empirical_coverage
from marketcausal_pfn.eval.run_tier3 import _ridge_adstock_predict_lift
from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.interventions import exact_do_lift
from marketcausal_pfn.scm_prior.spend_process import generate_spend
from marketcausal_pfn.scm_prior.transforms import compute_media_contribution, sample_response_params


def run_brand_search_stress_test(
    checkpoint_path: str | Path,
    real_baseline: np.ndarray,
    num_cases: int = 10,
    horizon_weeks: int = 104,
    seed: int = 2026,
    device: str = "cpu",
) -> dict[str, object]:
    """Run the zero-incrementality Brand-Search trap across multiple real-baseline slices."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MarketCausalPFN(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    wrapper = MarketCausalPFNInference(model, device=device)

    base_full = np.asarray(real_baseline, dtype=np.float32)
    horizon = min(horizon_weeks, len(base_full))
    max_off = max(0, len(base_full) - horizon)
    prior_cfg = PriorConfig(
        endogeneity_enabled=True,
        pulsing_channel_prob=0.5,
        null_channel_prob=0.0,
        synergy_prob=0.0,
    )

    brand_corrs = []
    ridge_brand_abs_err, pfn_unanc_brand_abs_err, pfn_anc_brand_abs_err = [], [], []
    pfn_unanc_brand_cov90, pfn_anc_brand_cov90 = [], []
    ridge_upper_abs_err, pfn_unanc_upper_abs_err, pfn_anc_upper_abs_err = [], [], []

    for i in range(num_cases):
        rng = np.random.default_rng(seed + i * 31)
        off = (i * 11) % (max_off + 1) if max_off > 0 else 0
        base = base_full[off : off + horizon]
        u_real = (base - float(np.mean(base))) / (float(np.std(base)) + 1e-6)

        # Generate 3 real channels + 1 Brand-Search slot (ch 3)
        sp_out = generate_spend(rng, horizon, 4, u_real, prior_cfg)
        spend = sp_out.spend.copy()
        resp = sample_response_params(rng, spend, float(np.median(np.maximum(base, 1.0))), prior_cfg)

        # Force channel 3 to be a ZERO-incrementality Brand-Search demand harvester
        resp.channels[3].beta_t[:] = 0.0
        acts_no_brand, media_no_brand = compute_media_contribution(spend, resp)

        total_dem = np.log(np.maximum(base + media_no_brand, 1e-6)).astype(np.float32)
        total_dem = (total_dem - float(np.mean(total_dem))) / (float(np.std(total_dem)) + 1e-6)
        upper_sig = np.mean(acts_no_brand[:, :2], axis=1).astype(np.float32)
        upper_sig = (upper_sig - float(np.mean(upper_sig))) / (float(np.std(upper_sig)) + 1e-6)

        driver_b = 0.82 * total_dem + 0.35 * upper_sig + 0.35 * rng.normal(0.0, 1.0, size=horizon).astype(np.float32)
        spend[:, 3] = (15.0 * np.exp(np.clip(0.5 * driver_b, -3.5, 3.5))).astype(np.float32)
        resp.channels[3].spend_scale = float(np.percentile(spend[:, 3], 90))

        acts, media_total = compute_media_contribution(spend, resp)
        y_obs = np.maximum(base + media_total, 0.0).astype(np.float32)
        brand_corrs.append(float(np.corrcoef(y_obs, spend[:, 3])[0, 1]))

        media_dict = {f"ch_{k}": spend[:, k] for k in range(3)}
        media_dict["brand_search"] = spend[:, 3]
        wrapper.fit_arrays(y=y_obs, media=media_dict)

        # Evaluate 4-week holdout (m=0.0) in the last quarter
        ts = horizon - 12
        te = horizon - 8

        # 1. Brand Search (true lift == 0.0)
        est_b_unanc = wrapper.do("brand_search", ts, te, multiplier=0.0)
        ridge_b = _ridge_adstock_predict_lift(y_obs, spend, 3, ts, te, multiplier=0.0)
        ridge_brand_abs_err.append(abs(ridge_b))
        pfn_unanc_brand_abs_err.append(abs(est_b_unanc.mean_lift))
        pfn_unanc_brand_cov90.append(float(est_b_unanc.ci90[0] <= 0.0 <= est_b_unanc.ci90[1]))

        # 2. Upper-funnel genuine channels (ch_0..ch_2)
        upper_trues = []
        for k in range(3):
            tl = exact_do_lift(spend, resp, media_total, k, ts, te, 0.0, factual_activations=acts)
            upper_trues.append(tl)
            est_u = wrapper.do(f"ch_{k}", ts, te, multiplier=0.0)
            ridge_u = _ridge_adstock_predict_lift(y_obs, spend, k, ts, te, multiplier=0.0)
            ridge_upper_abs_err.append(abs(ridge_u - tl))
            pfn_unanc_upper_abs_err.append(abs(est_u.mean_lift - tl))

        # 3. Inject 1 earlier Brand-Search holdout experiment (true lift = 0.0, noisy measurement)
        a_ts, a_te = horizon // 2, horizon // 2 + 4
        y_scale = float(np.median(y_obs))
        a_se = 0.03 * y_scale
        a_hat = float(rng.normal(0.0, a_se))
        wrapper.add_anchor("brand_search", a_ts, a_te, lift_hat=a_hat, lift_se=a_se, multiplier=0.0)

        est_b_anc = wrapper.do("brand_search", ts, te, multiplier=0.0)
        pfn_anc_brand_abs_err.append(abs(est_b_anc.mean_lift))
        pfn_anc_brand_cov90.append(float(est_b_anc.ci90[0] <= 0.0 <= est_b_anc.ci90[1]))

        for k in range(3):
            est_u_anc = wrapper.do(f"ch_{k}", ts, te, multiplier=0.0)
            pfn_anc_upper_abs_err.append(abs(est_u_anc.mean_lift - upper_trues[k]))

    return {
        "checkpoint": str(checkpoint_path),
        "step": int(ckpt.get("step", -1)),
        "num_cases": num_cases,
        "horizon_weeks": horizon,
        "mean_brand_sales_corr": float(np.mean(brand_corrs)),
        "brand_search_hallucination_mae": {
            "ridge_adstock": float(np.mean(ridge_brand_abs_err)),
            "pfn_unanchored": float(np.mean(pfn_unanc_brand_abs_err)),
            "pfn_anchored": float(np.mean(pfn_anc_brand_abs_err)),
        },
        "brand_search_zero_in_ci90": {
            "pfn_unanchored": float(np.mean(pfn_unanc_brand_cov90)),
            "pfn_anchored": float(np.mean(pfn_anc_brand_cov90)),
        },
        "upper_funnel_mae": {
            "ridge_adstock": float(np.mean(ridge_upper_abs_err)),
            "pfn_unanchored": float(np.mean(pfn_unanc_upper_abs_err)),
            "pfn_anchored": float(np.mean(pfn_anc_upper_abs_err)),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Brand-Search Confounding Stress Test.")
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--baseline-csv", type=str, default="data/mmm_stan.csv")
    parser.add_argument("--baseline-col", type=str, default="sales")
    parser.add_argument("--cases", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=104)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args(argv)

    df = load_mmm_stan_proxy(args.baseline_csv)
    baseline = df[args.baseline_col].cast(pl.Float64).to_numpy()
    report = run_brand_search_stress_test(
        checkpoint_path=args.checkpoint,
        real_baseline=baseline,
        num_cases=args.cases,
        horizon_weeks=args.horizon,
        device=args.device,
    )
    bs = report["brand_search_hallucination_mae"]
    uf = report["upper_funnel_mae"]
    cov = report["brand_search_zero_in_ci90"]
    print(f"Brand-Search Stress Test | step={report['step']} | mean r(brand, sales)={report['mean_brand_sales_corr']:.3f}")
    print(
        f"  Brand-Search Hallucination MAE (truth=0): "
        f"Ridge={bs['ridge_adstock']:,.0f} | PFN(unanc)={bs['pfn_unanchored']:,.0f} | PFN(anc)={bs['pfn_anchored']:,.0f}"
    )
    print(
        f"  Zero-in-CI90 Coverage on Brand Search:   "
        f"PFN(unanc)={cov['pfn_unanchored']*100:.1f}% | PFN(anc)={cov['pfn_anchored']*100:.1f}%"
    )
    print(
        f"  Upper-Funnel Channel MAE:                "
        f"Ridge={uf['ridge_adstock']:,.0f} | PFN(unanc)={uf['pfn_unanchored']:,.0f} | PFN(anc)={uf['pfn_anchored']:,.0f}"
    )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
