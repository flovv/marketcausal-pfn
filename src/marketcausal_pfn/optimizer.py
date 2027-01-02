"""Uncertainty-aware budget allocation optimizer powered by MarketCausal-PFN."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from marketcausal_pfn.model.inference import InterventionEstimate, MarketCausalPFNInference


@dataclass
class ChannelAllocation:
    """Optimized spend and causal lift summary for a single channel."""

    channel: str
    current_spend: float
    recommended_spend: float
    multiplier: float
    expected_lift: float
    ci50: tuple[float, float]
    ci90: tuple[float, float]
    ci90_width: float
    marginal_iroas: float
    average_iroas: float


@dataclass
class BudgetOptimizationResult:
    """Full portfolio optimization result with uncertainty diagnostics."""

    t_start: int
    t_end: int
    current_total_spend: float
    target_total_spend: float
    allocated_total_spend: float
    risk_aversion: float
    expected_total_lift_delta: float
    portfolio_ci90_delta: tuple[float, float]
    allocations: list[ChannelAllocation]
    converged: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "allocations"},
            "allocations": [asdict(a) for a in self.allocations],
        }


def _pava_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (PAVA) for non-decreasing isotonic projection."""
    vals = np.asarray(y, dtype=np.float64)
    blocks: list[list[float]] = []
    for v in vals:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    out = np.empty(len(vals), dtype=np.float64)
    idx = 0
    for s, c in blocks:
        cnt = int(c)
        out[idx : idx + cnt] = s / c
        idx += cnt
    return out


def estimate_marginal_iroas(
    inference: MarketCausalPFNInference,
    channel_window_spend: dict[str, float],
    t_start: int,
    t_end: int,
    at_multiplier: float = 1.0,
    grid_multipliers: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
) -> dict[str, float]:
    """Estimate smooth marginal iROAS per channel via a single batched response-curve pass.

    Evaluates all ``(channel, multiplier)`` grid points in a single ``do_batch`` call
    (avoiding cross-batch query-decoder self-attention drift), projects each curve to be
    monotone non-decreasing via PAVA, fits a shape-preserving PCHIP spline, and returns
    ``d(Lift)/d(Spend)`` evaluated at ``at_multiplier``.
    """
    channels = list(channel_window_spend.keys())
    if not channels:
        raise ValueError("channel_window_spend must contain at least one channel.")

    grid = np.array(sorted({float(m) for m in grid_multipliers} | {float(at_multiplier)}), dtype=np.float64)
    queries = [(ch, t_start, t_end, float(m)) for ch in channels for m in grid]
    ests = inference.do_batch(queries)

    n_g = len(grid)
    mroi: dict[str, float] = {}
    for i, ch in enumerate(channels):
        sp = float(channel_window_spend[ch])
        if sp <= 0.0:
            mroi[ch] = 0.0
            continue
        ys = np.array([ests[i * n_g + j].mean_lift for j in range(n_g)], dtype=np.float64)
        spl = PchipInterpolator(grid, _pava_nondecreasing(ys))
        mroi[ch] = float(max(spl.derivative()(float(at_multiplier)) / sp, 0.0))
    return mroi


def optimize_budget_allocation(
    inference: MarketCausalPFNInference,
    channel_window_spend: dict[str, float],
    t_start: int,
    t_end: int,
    total_budget: float | None = None,
    min_mult: float = 0.25,
    max_mult: float = 2.0,
    risk_aversion: float = 0.25,
    grid_multipliers: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
) -> BudgetOptimizationResult:
    """Optimize channel spend multipliers to maximize risk-adjusted incremental lift.

    Objective:
        max_m  sum_k [ (E[Delta Y_k(m_k)] - E[Delta Y_k(1.0)]) - risk_aversion * half_width_90_k(m_k) ]
        s.t.   sum_k m_k * S_k <= total_budget
               min_mult <= m_k <= max_mult

    Uses a single batched PFN forward pass across all (channel, multiplier) grid points,
    fits smooth shape-preserving PCHIP splines, and solves via SLSQP with exact gradients.

    Practical guidance:
        Fit the predictor on the **full** observed history, then pass a **recent planning
        window** (e.g., last 13--26 weeks) via ``t_start`` / ``t_end`` when optimizing
        next-period budgets after potential structural shifts. For ranking marginal ROI
        across channels, prefer the spline-based ``marginal_iroas`` returned here over
        raw unsmoothed ``do(1.10) - do(1.00)`` finite differences.
    """
    channels = list(channel_window_spend.keys())
    if not channels:
        raise ValueError("channel_window_spend must contain at least one channel.")
    if min_mult < 0.0 or max_mult < min_mult:
        raise ValueError(f"Invalid multiplier bounds: [{min_mult}, {max_mult}]")

    base_spend = np.array([max(float(channel_window_spend[c]), 0.0) for c in channels], dtype=np.float64)
    current_total = float(base_spend.sum())
    if current_total <= 0.0:
        raise ValueError("Total current window spend must be positive to optimize allocation.")

    budget = current_total if total_budget is None else float(total_budget)
    grid = np.array(sorted({float(m) for m in grid_multipliers} | {min_mult, 1.0, max_mult}), dtype=np.float64)
    idx_one = int(np.argmin(np.abs(grid - 1.0)))

    # Single batched PFN decoder pass across all (channel, multiplier) grid points
    queries = [(ch, t_start, t_end, float(m)) for ch in channels for m in grid]
    ests: list[InterventionEstimate] = inference.do_batch(queries)

    n_ch = len(channels)
    n_g = len(grid)
    means = np.zeros((n_ch, n_g), dtype=np.float64)
    lo90s = np.zeros((n_ch, n_g), dtype=np.float64)
    hi90s = np.zeros((n_ch, n_g), dtype=np.float64)

    idx = 0
    for i in range(n_ch):
        for j in range(n_g):
            e = ests[idx]
            means[i, j] = e.mean_lift
            lo90s[i, j] = e.ci90[0]
            hi90s[i, j] = e.ci90[1]
            idx += 1

    # Zero-center relative to m=1.0 so no-change reallocation has exact 0.0 lift delta
    base_offset = means[:, idx_one : idx_one + 1].copy()
    means_centered = means - base_offset
    half_w90 = 0.5 * np.maximum(hi90s - lo90s, 0.0)

    mean_splines = [PchipInterpolator(grid, means_centered[i]) for i in range(n_ch)]
    mean_derivs = [s.derivative() for s in mean_splines]
    unc_splines = [PchipInterpolator(grid, half_w90[i]) for i in range(n_ch)]
    unc_derivs = [s.derivative() for s in unc_splines]

    # Scale objective to O(1) for reliable SLSQP convergence across $10k to $100M brands
    obj_scale = max(float(np.max(np.abs(means_centered))), 1.0)

    def neg_objective(m: np.ndarray) -> float:
        val = sum(
            float(mean_splines[i](m[i])) - risk_aversion * float(unc_splines[i](m[i]))
            for i in range(n_ch)
        )
        return -val / obj_scale

    def neg_grad(m: np.ndarray) -> np.ndarray:
        g = np.array(
            [
                -(float(mean_derivs[i](m[i])) - risk_aversion * float(unc_derivs[i](m[i]))) / obj_scale
                for i in range(n_ch)
            ],
            dtype=np.float64,
        )
        return g

    # Initial feasible guess: uniform proportional scaling clipped to bounds
    init_scale = np.clip(budget / current_total, min_mult, max_mult)
    m0 = np.full(n_ch, init_scale, dtype=np.float64)
    bounds = [(min_mult, max_mult) if base_spend[i] > 0.0 else (1.0, 1.0) for i in range(n_ch)]
    constraints = [
        {
            "type": "ineq",
            "fun": lambda m: (budget - float(np.dot(m, base_spend))) / current_total,
            "jac": lambda m: -base_spend / current_total,
        }
    ]

    res = minimize(
        neg_objective,
        m0,
        jac=neg_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-9},
    )
    m_opt = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])

    # Evaluate final optimized multipliers directly through the PFN for exact credible intervals
    final_ests = inference.do_batch([(ch, t_start, t_end, float(m_opt[i])) for i, ch in enumerate(channels)])
    mono_derivs = [PchipInterpolator(grid, _pava_nondecreasing(means_centered[i])).derivative() for i in range(n_ch)]

    allocations: list[ChannelAllocation] = []
    tot_lift = 0.0
    tot_lo90 = 0.0
    tot_hi90 = 0.0

    for i, ch in enumerate(channels):
        cur_s = float(base_spend[i])
        rec_s = float(m_opt[i] * cur_s)
        fe = final_ests[i]
        off = float(base_offset[i, 0])

        exp_lift = float(fe.mean_lift - off)
        ci50 = (float(fe.ci50[0] - off), float(fe.ci50[1] - off))
        ci90 = (float(fe.ci90[0] - off), float(fe.ci90[1] - off))

        marg_iroas = float(max(mono_derivs[i](float(m_opt[i])) / cur_s, 0.0)) if cur_s > 0 else 0.0
        d_spend_from_base = rec_s - cur_s
        avg_iroas = float(exp_lift / d_spend_from_base) if abs(d_spend_from_base) > 1e-6 else marg_iroas

        tot_lift += exp_lift
        tot_lo90 += ci90[0]
        tot_hi90 += ci90[1]

        allocations.append(
            ChannelAllocation(
                channel=ch,
                current_spend=cur_s,
                recommended_spend=rec_s,
                multiplier=float(m_opt[i]),
                expected_lift=exp_lift,
                ci50=ci50,
                ci90=ci90,
                ci90_width=float(ci90[1] - ci90[0]),
                marginal_iroas=marg_iroas,
                average_iroas=avg_iroas,
            )
        )

    return BudgetOptimizationResult(
        t_start=t_start,
        t_end=t_end,
        current_total_spend=current_total,
        target_total_spend=budget,
        allocated_total_spend=float(sum(a.recommended_spend for a in allocations)),
        risk_aversion=float(risk_aversion),
        expected_total_lift_delta=float(tot_lift),
        portfolio_ci90_delta=(float(tot_lo90), float(tot_hi90)),
        allocations=allocations,
        converged=bool(res.success),
        message=str(res.message),
    )
