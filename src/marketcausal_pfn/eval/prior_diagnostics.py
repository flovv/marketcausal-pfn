"""Summary-statistic sanity check comparing synthetic SCM priors against real MMM data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from marketcausal_pfn.eval.datasets import load_mmm_stan_proxy
from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.generator import ROLE_MEDIA, SyntheticSCMGenerator


def _lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3 or np.std(x) < 1e-8:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def summarize_panel(y: np.ndarray, spend: np.ndarray) -> dict[str, float]:
    """Compute scale-invariant summary statistics for a single (target, spend) panel."""
    y = np.asarray(y, dtype=np.float64)
    spend = np.asarray(spend, dtype=np.float64)
    if spend.ndim == 1:
        spend = spend[:, None]

    # Target stats
    y_ac1 = _lag1_autocorr(y)
    y_diff = np.diff(y)
    y_diff_kurt = float(stats.kurtosis(y_diff, fisher=True)) if np.std(y_diff) > 1e-8 else 0.0
    y_skew = float(stats.skew(y)) if np.std(y) > 1e-8 else 0.0

    # Spend stats across channels
    zero_fracs = np.mean(spend <= 1e-6, axis=0)
    ac1s = np.array([_lag1_autocorr(spend[:, k]) for k in range(spend.shape[1])])
    y_corrs = np.array(
        [
            float(np.corrcoef(y, spend[:, k])[0, 1])
            if np.std(y) > 1e-8 and np.std(spend[:, k]) > 1e-8
            else 0.0
            for k in range(spend.shape[1])
        ]
    )

    # Off-diagonal cross-channel correlation
    active_cols = [k for k in range(spend.shape[1]) if np.std(spend[:, k]) > 1e-8]
    if len(active_cols) >= 2:
        cmat = np.corrcoef(spend[:, active_cols].T)
        iu = np.triu_indices(len(active_cols), k=1)
        off_diag = np.abs(cmat[iu])
        mean_abs_corr = float(np.mean(off_diag))
        max_abs_corr = float(np.max(off_diag))
    else:
        mean_abs_corr = 0.0
        max_abs_corr = 0.0

    return {
        "y_ac1": y_ac1,
        "y_diff_kurtosis": y_diff_kurt,
        "y_skew": y_skew,
        "spend_zero_frac_mean": float(np.mean(zero_fracs)),
        "spend_zero_frac_max": float(np.max(zero_fracs)),
        "spend_ac1_mean": float(np.mean(ac1s)),
        "spend_xcorr_abs_mean": mean_abs_corr,
        "spend_xcorr_abs_max": max_abs_corr,
        "y_spend_corr_abs_mean": float(np.mean(np.abs(y_corrs))),
    }


def summarize_prior(cfg: PriorConfig, num_episodes: int = 120, seed: int = 0) -> dict[str, float]:
    """Sample episodes from a synthetic PriorConfig and aggregate summary stats."""
    gen = SyntheticSCMGenerator(cfg, seed=seed)
    rows: list[dict[str, float]] = []
    for _ in range(num_episodes):
        ep = gen.sample_episode()
        x = ep["x_obs"]
        v_type = ep["v_type"]
        assert isinstance(x, np.ndarray) and isinstance(v_type, np.ndarray)
        y = x[:, 0]
        media_idx = np.where(v_type == ROLE_MEDIA)[0]
        spend = x[:, media_idx]
        rows.append(summarize_panel(y, spend))
    keys = rows[0].keys()
    return {k: float(np.median([r[k] for r in rows])) for k in keys}


def format_comparison_table(
    real_name: str,
    real_stats: dict[str, float],
    prior_stats: dict[str, dict[str, float]],
) -> str:
    metrics = list(real_stats.keys())
    headers = ["Metric", real_name] + list(prior_stats.keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for m in metrics:
        row = [f"`{m}`", f"{real_stats[m]:.3f}"]
        for name in prior_stats:
            row.append(f"{prior_stats[name][m]:.3f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare synthetic SCM priors to real MMM data.")
    parser.add_argument("--mmm-stan", type=str, default="data/mmm_stan.csv")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--episodes", type=int, default=120)
    args = parser.parse_args()

    df = load_mmm_stan_proxy(args.mmm_stan)
    spend_cols = [c for c in df.columns if c.startswith("mdsp_")]
    y = df["sales"].cast(pl.Float64).to_numpy()
    spend = np.column_stack([df[c].cast(pl.Float64).to_numpy() for c in spend_cols])

    real_stats = summarize_panel(y, spend)
    prior_stats: dict[str, dict[str, float]] = {}
    for name in ("prior_v1_clean", "prior_v2_realistic", "prior_v3_adversarial"):
        cfg = PriorConfig.from_yaml(Path(args.config_dir) / f"{name}.yaml")
        prior_stats[name] = summarize_prior(cfg, num_episodes=args.episodes)

    print(f"Real dataset: {args.mmm_stan} ({df.height} weeks, {len(spend_cols)} spend channels)")
    print(format_comparison_table("mmm_stan (real)", real_stats, prior_stats))


if __name__ == "__main__":
    main()
