"""FastMCP Agentic Tool Server & stateful Python service for MarketCausal-PFN.

Exposes 5 tools with automated uncertainty & experiment-trust diagnostics on every call:
  1. load_brand_data
  2. estimate_response_curves
  3. simulate_do_intervention
  4. calibrate_with_geolift  (includes Chen & Lim 2026 noisy-experiment trust tier)
  5. optimize_budget         (uncertainty-aware SLSQP allocation)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
import torch

from marketcausal_pfn.bridges import export_meridian_roi_priors, export_pymc_lift_priors
from marketcausal_pfn.model.inference import InterventionEstimate, MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.optimizer import optimize_budget_allocation


def _experiment_trust_diagnostic(lift_hat: float, lift_se: float) -> dict[str, Any]:
    """Grade geo-lift / holdout precision per Chen & Lim (2026) to guard against noisy tests."""
    se = max(float(lift_se), 1e-8)
    snr = abs(float(lift_hat)) / se
    if snr >= 3.0:
        tier = "HIGH"
        note = "High-precision experiment (SNR >= 3.0); safe to anchor channel lift."
    elif snr >= 1.5:
        tier = "MODERATE"
        note = "Moderate experiment precision (1.5 <= SNR < 3.0); anchor shifts posterior conservatively."
    else:
        tier = "LOW_NOISY_WARNING"
        note = (
            "Noisy experiment (SNR < 1.5). Per Chen & Lim (2026), noisy experiments can degrade "
            "RoAS recovery—treat anchored estimates cautiously and consider a longer or higher-powered test."
        )
    return {
        "snr": round(snr, 3),
        "trust_tier": tier,
        "diagnostic_note": note,
    }


def _estimate_diagnostic(est: InterventionEstimate) -> dict[str, Any]:
    """Attach plain-English uncertainty diagnostics to any single do() estimate."""
    width90 = float(est.ci90[1] - est.ci90[0])
    denom = max(abs(est.mean_lift), 1e-6)
    rel_width = width90 / denom
    crosses_zero = bool(est.ci90[0] <= 0.0 <= est.ci90[1])
    if crosses_zero:
        certainty = "LOW_CROSSES_ZERO"
    elif rel_width > 1.5:
        certainty = "MODERATE_WIDE_CI"
    else:
        certainty = "HIGH"
    return {
        **asdict(est),
        "ci90_width": width90,
        "relative_ci90_width": round(rel_width, 3),
        "crosses_zero": crosses_zero,
        "certainty_tier": certainty,
    }


class MarketCausalToolService:
    """Stateful backend powering both Python callers and the FastMCP server."""

    def __init__(self, default_checkpoint: str | Path = "", device: str = "cpu") -> None:
        self.device = device
        self.checkpoint_path: str = str(default_checkpoint)
        self._model: MarketCausalPFN | None = None
        self._inference: MarketCausalPFNInference | None = None
        self._spend_arrays: dict[str, np.ndarray] = {}
        self._num_steps: int = 0
        self._anchors_applied: list[dict[str, Any]] = []

    def _ensure_model(self, checkpoint_path: str = "") -> MarketCausalPFN:
        path_str = checkpoint_path or self.checkpoint_path
        if self._model is not None and (not path_str or path_str == self.checkpoint_path):
            return self._model
        if not path_str:
            raise ValueError("No checkpoint_path provided. Pass a trained .pt checkpoint path.")
        p = Path(path_str)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        ckpt = torch.load(p, map_location=self.device, weights_only=False)
        model = MarketCausalPFN(ModelConfig(**ckpt["model_config"])).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self._model = model
        self.checkpoint_path = str(p)
        return model

    def _require_fitted(self) -> MarketCausalPFNInference:
        if self._inference is None:
            raise RuntimeError("No brand dataset loaded. Call load_brand_data() first.")
        return self._inference

    def load_brand_data(
        self,
        csv_path: str,
        target_col: str,
        media_cols: Sequence[str],
        control_cols: Sequence[str] = (),
        price_cols: Sequence[str] = (),
        checkpoint_path: str = "",
    ) -> dict[str, Any]:
        """Load a weekly brand CSV, fit the zero-shot PFN context, and return panel metadata."""
        model = self._ensure_model(checkpoint_path)
        csv_file = Path(csv_path)
        if not csv_file.exists():
            raise FileNotFoundError(f"Brand CSV not found: {csv_file}")

        df = pl.read_csv(csv_file)
        y = df[target_col].cast(pl.Float64).to_numpy()
        media = {c: df[c].cast(pl.Float64).to_numpy() for c in media_cols}
        controls = {c: df[c].cast(pl.Float64).to_numpy() for c in control_cols}
        prices = {c: df[c].cast(pl.Float64).to_numpy() for c in price_cols}

        inf = MarketCausalPFNInference(model, device=self.device)
        inf.fit_arrays(y=y, media=media, controls=controls, prices=prices)
        self._inference = inf
        self._spend_arrays = {k: np.asarray(v, dtype=np.float64) for k, v in media.items()}
        self._num_steps = len(y)
        self._anchors_applied = []

        return {
            "status": "loaded",
            "checkpoint": self.checkpoint_path,
            "num_weeks": self._num_steps,
            "target_col": target_col,
            "media_cols": list(media_cols),
            "control_cols": list(control_cols),
            "price_cols": list(price_cols),
            "active_anchors": 0,
        }

    def estimate_response_curves(
        self,
        channel: str,
        t_start: int | None = None,
        t_end: int | None = None,
        multipliers: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    ) -> dict[str, Any]:
        """Estimate zero-shot diminishing-returns response curve with 50%/90% credible bands."""
        inf = self._require_fitted()
        ts = max(0, self._num_steps - 4) if t_start is None else int(t_start)
        te = self._num_steps if t_end is None else int(t_end)
        curve = inf.response_curves(channel, t_start=ts, t_end=te, multipliers=multipliers)
        window_spend = (
            float(np.sum(self._spend_arrays[channel][ts:te])) if channel in self._spend_arrays else 0.0
        )
        return {
            "channel": channel,
            "t_start": ts,
            "t_end": te,
            "window_baseline_spend": window_spend,
            "active_anchors": len(self._anchors_applied),
            "points": [_estimate_diagnostic(pt) for pt in curve],
        }

    def simulate_do_intervention(
        self,
        channel: str,
        t_start: int,
        t_end: int,
        multiplier: float,
    ) -> dict[str, Any]:
        """Simulate a single counterfactual do(S_{k, t_start:t_end} = multiplier * S) query."""
        inf = self._require_fitted()
        est = inf.do(channel, t_start=int(t_start), t_end=int(t_end), multiplier=float(multiplier))
        diag = _estimate_diagnostic(est)
        window_spend = (
            float(np.sum(self._spend_arrays[channel][t_start:t_end]))
            if channel in self._spend_arrays
            else 0.0
        )
        delta_spend = (float(multiplier) - 1.0) * window_spend
        diag["delta_spend"] = delta_spend
        diag["implied_iroas"] = (
            float(est.mean_lift / delta_spend) if abs(delta_spend) > 1e-6 else None
        )
        diag["active_anchors"] = len(self._anchors_applied)
        return diag

    def calibrate_with_geolift(
        self,
        channel: str,
        t_start: int,
        t_end: int,
        lift_hat: float,
        lift_se: float,
        multiplier: float = 0.0,
    ) -> dict[str, Any]:
        """Inject an experimental geo-lift / holdout result in-context and return trust diagnostics."""
        inf = self._require_fitted()
        before = inf.do(channel, t_start=int(t_start), t_end=int(t_end), multiplier=float(multiplier))
        inf.add_anchor(
            channel=channel,
            t_start=int(t_start),
            t_end=int(t_end),
            lift_hat=float(lift_hat),
            lift_se=float(lift_se),
            multiplier=float(multiplier),
        )
        after = inf.do(channel, t_start=int(t_start), t_end=int(t_end), multiplier=float(multiplier))
        trust = _experiment_trust_diagnostic(lift_hat, lift_se)

        record = {
            "channel": channel,
            "t_start": int(t_start),
            "t_end": int(t_end),
            "multiplier": float(multiplier),
            "lift_hat": float(lift_hat),
            "lift_se": float(lift_se),
            **trust,
        }
        self._anchors_applied.append(record)
        return {
            "status": "calibrated",
            "anchor": record,
            "total_active_anchors": len(self._anchors_applied),
            "posterior_before": _estimate_diagnostic(before),
            "posterior_after": _estimate_diagnostic(after),
            "mean_shift": float(after.mean_lift - before.mean_lift),
        }

    def optimize_budget(
        self,
        t_start: int | None = None,
        t_end: int | None = None,
        total_budget: float | None = None,
        min_mult: float = 0.25,
        max_mult: float = 2.0,
        risk_aversion: float = 0.25,
        channels: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run uncertainty-aware budget reallocation across media channels."""
        inf = self._require_fitted()
        ts = max(0, self._num_steps - 4) if t_start is None else int(t_start)
        te = self._num_steps if t_end is None else int(t_end)
        ch_list = list(self._spend_arrays.keys()) if channels is None else list(channels)
        window_spend = {c: float(np.sum(self._spend_arrays[c][ts:te])) for c in ch_list}

        res = optimize_budget_allocation(
            inference=inf,
            channel_window_spend=window_spend,
            t_start=ts,
            t_end=te,
            total_budget=total_budget,
            min_mult=min_mult,
            max_mult=max_mult,
            risk_aversion=risk_aversion,
        )
        out = res.to_dict()
        out["active_anchors"] = len(self._anchors_applied)
        return out

    def export_mmm_priors(
        self,
        framework: str = "pymc",
        t_start: int | None = None,
        t_end: int | None = None,
        temper_factor: float = 2.5,
        channels: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export tempered empirical-Bayes priors for PyMC-Marketing or Google Meridian."""
        inf = self._require_fitted()
        ts = max(0, self._num_steps - 4) if t_start is None else int(t_start)
        te = self._num_steps if t_end is None else int(t_end)
        ch_list = list(self._spend_arrays.keys()) if channels is None else list(channels)
        window_spend = {c: float(np.sum(self._spend_arrays[c][ts:te])) for c in ch_list}

        fw = framework.lower().strip()
        if fw in ("pymc", "pymc-marketing", "pymc_marketing"):
            rows = export_pymc_lift_priors(
                inference=inf,
                channel_window_spend=window_spend,
                t_start=ts,
                t_end=te,
                temper_factor=temper_factor,
                as_polars=False,
            )
            return {
                "framework": "pymc_marketing",
                "t_start": ts,
                "t_end": te,
                "temper_factor": float(temper_factor),
                "active_anchors": len(self._anchors_applied),
                "lift_test_rows": rows,
            }
        if fw in ("meridian", "google_meridian", "google-meridian"):
            out = export_meridian_roi_priors(
                inference=inf,
                channel_window_spend=window_spend,
                t_start=ts,
                t_end=te,
                temper_factor=temper_factor,
            )
            out["active_anchors"] = len(self._anchors_applied)
            return out
        raise ValueError(f"Unsupported framework '{framework}'. Expected 'pymc' or 'meridian'.")


def create_mcp_server(default_checkpoint: str = "", device: str = "cpu"):
    """Create a FastMCP server exposing MarketCausal-PFN tools for agentic clients."""
    try:
        from fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "FastMCP is not installed. Install with: pip install 'marketcausal-pfn[mcp]'"
        ) from exc

    service = MarketCausalToolService(default_checkpoint=default_checkpoint, device=device)
    mcp = FastMCP("MarketCausal-PFN")

    @mcp.tool()
    def load_brand_data(
        csv_path: str,
        target_col: str,
        media_cols: list[str],
        control_cols: list[str] | None = None,
        price_cols: list[str] | None = None,
        checkpoint_path: str = "",
    ) -> dict[str, Any]:
        """Load a weekly marketing CSV and encode it zero-shot into MarketCausal-PFN."""
        return service.load_brand_data(
            csv_path=csv_path,
            target_col=target_col,
            media_cols=media_cols,
            control_cols=control_cols or [],
            price_cols=price_cols or [],
            checkpoint_path=checkpoint_path,
        )

    @mcp.tool()
    def estimate_response_curves(
        channel: str,
        t_start: int | None = None,
        t_end: int | None = None,
        multipliers: list[float] | None = None,
    ) -> dict[str, Any]:
        """Estimate zero-shot diminishing-returns response curves with 50%/90% credible bands."""
        mults = multipliers or [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
        return service.estimate_response_curves(
            channel=channel, t_start=t_start, t_end=t_end, multipliers=mults
        )

    @mcp.tool()
    def simulate_do_intervention(
        channel: str,
        t_start: int,
        t_end: int,
        multiplier: float,
    ) -> dict[str, Any]:
        """Simulate a counterfactual spend intervention do(S = multiplier * S) with uncertainty diagnostics."""
        return service.simulate_do_intervention(
            channel=channel, t_start=t_start, t_end=t_end, multiplier=multiplier
        )

    @mcp.tool()
    def calibrate_with_geolift(
        channel: str,
        t_start: int,
        t_end: int,
        lift_hat: float,
        lift_se: float,
        multiplier: float = 0.0,
    ) -> dict[str, Any]:
        """Condition MarketCausal-PFN in-context on a geo-lift/holdout result with noise/trust diagnostics."""
        return service.calibrate_with_geolift(
            channel=channel,
            t_start=t_start,
            t_end=t_end,
            lift_hat=lift_hat,
            lift_se=lift_se,
            multiplier=multiplier,
        )

    @mcp.tool()
    def optimize_budget(
        t_start: int | None = None,
        t_end: int | None = None,
        total_budget: float | None = None,
        min_mult: float = 0.25,
        max_mult: float = 2.0,
        risk_aversion: float = 0.25,
        channels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Optimize multi-channel budget allocation maximizing risk-adjusted incremental sales lift."""
        return service.optimize_budget(
            t_start=t_start,
            t_end=t_end,
            total_budget=total_budget,
            min_mult=min_mult,
            max_mult=max_mult,
            risk_aversion=risk_aversion,
            channels=channels,
        )

    @mcp.tool()
    def export_mmm_priors(
        framework: str = "pymc",
        t_start: int | None = None,
        t_end: int | None = None,
        temper_factor: float = 2.5,
        channels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Export tempered empirical-Bayes priors for PyMC-Marketing ('pymc') or Google Meridian ('meridian')."""
        return service.export_mmm_priors(
            framework=framework,
            t_start=t_start,
            t_end=t_end,
            temper_factor=temper_factor,
            channels=channels,
        )

    return mcp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the MarketCausal-PFN FastMCP tool server.")
    parser.add_argument("--checkpoint", type=str, default="", help="Default trained .pt checkpoint path.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    mcp = create_mcp_server(default_checkpoint=args.checkpoint, device=args.device)
    mcp.run()


if __name__ == "__main__":
    main()
