"""End-to-end Tier 2 Benchmark: Real Dominick's Finer Foods Cross-Store DiD Validation.

Isolates asynchronous store-level promotional events (deal_S / deal_B / deal_C) across
matched Dominick's stores, computes the real-world Cross-Store Difference-in-Differences
(DiD) causal lift benchmark, and grades zero-shot single-store MarketCausal-PFN predictions
(plus in-context DiD anchor conditioning) against Ridge+Adstock.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from marketcausal_pfn.eval.datasets import load_dominicks_category
from marketcausal_pfn.eval.rct_confound_bench import empirical_coverage
from marketcausal_pfn.eval.retail_panel_bench import compute_did_lift, evaluate_promo_alignment
from marketcausal_pfn.eval.run_tier3 import _ridge_adstock_predict_lift
from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig


def _find_contiguous_runs(series: np.ndarray, min_len: int = 1, max_len: int = 6, thresh: float = 0.05) -> list[tuple[int, int]]:
    """Find contiguous active runs [start, end) where promo intensity > thresh."""
    runs: list[tuple[int, int]] = []
    n = len(series)
    i = 0
    while i < n:
        if series[i] > thresh:
            j = i
            while j < n and series[j] > thresh:
                j += 1
            if min_len <= (j - i) <= max_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def run_tier2_dominicks_benchmark(
    checkpoint_path: str | Path,
    movement_csv: str | Path,
    promo_col: str = "deal_S",
    max_events: int = 40,
    min_weeks: int = 120,
    pre_window: int = 6,
    top_upcs: int | None = 5,
    promo_agg: str = "share",
    device: str = "cpu",
) -> dict[str, object]:
    """Run Tier 2 real retail panel DiD alignment benchmark on a Dominick's category CSV."""
    panel = load_dominicks_category(
        movement_csv, min_weeks=min_weeks, top_upcs=top_upcs, promo_agg=promo_agg
    )

    # Build aligned Store x Week matrices over the common dense week grid
    week_counts = panel.group_by("week_id").len().sort("len", descending=True)
    n_stores_total = panel["store_id"].n_unique()
    common_weeks = (
        week_counts.filter(pl.col("len") >= int(0.85 * n_stores_total))["week_id"].sort().to_list()
    )
    if len(common_weeks) < 60:
        raise ValueError(f"Insufficient common weeks ({len(common_weeks)}) in {movement_csv}")

    # Keep stores covering >= 95% of common_weeks (take up to 208 weeks for model context)
    common_weeks = common_weeks[:208]
    week_to_idx = {w: idx for idx, w in enumerate(common_weeks)}
    t_len = len(common_weeks)

    sub = panel.filter(pl.col("week_id").is_in(common_weeks))
    store_data: dict[int, dict[str, np.ndarray]] = {}
    for store_id, grp in sub.group_by("store_id"):
        sid = int(store_id[0]) if isinstance(store_id, tuple) else int(store_id)
        if grp.height < int(0.95 * t_len):
            continue
        units = np.full(t_len, np.nan, dtype=np.float32)
        price = np.full(t_len, np.nan, dtype=np.float32)
        deals = {c: np.zeros(t_len, dtype=np.float32) for c in ("deal_B", "deal_C", "deal_S")}
        for row in grp.iter_rows(named=True):
            wi = week_to_idx[row["week_id"]]
            units[wi] = float(row["units"])
            price[wi] = float(row["avg_price"]) if row["avg_price"] is not None else np.nan
            for c in deals:
                deals[c][wi] = float(row[c])
        # Simple linear interpolation for rare missing store-weeks
        for arr in (units, price):
            bad = ~np.isfinite(arr)
            if bad.any() and (~bad).any():
                arr[bad] = np.interp(np.where(bad)[0], np.where(~bad)[0], arr[~bad])
        store_data[sid] = {"units": units, "log_price": np.log(np.maximum(price, 1e-3)), **deals}

    if len(store_data) < 4:
        raise ValueError(f"Need at least 4 complete stores for DiD matching, found {len(store_data)}")

    store_ids = sorted(store_data.keys())
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MarketCausalPFN(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    wrapper = MarketCausalPFNInference(model, device=device)

    did_lifts, pfn_lifts, pfn_lo90, pfn_hi90, ridge_lifts = [], [], [], [], []
    anc_before_err, anc_after_err = [], []
    latencies_ms = []

    for sid in store_ids:
        if len(did_lifts) >= max_events:
            break
        s = store_data[sid]
        runs = _find_contiguous_runs(s[promo_col], min_len=1, max_len=4)
        # Keep clean interior runs with pre_window headroom
        clean_runs = [
            (ts, te)
            for ts, te in runs
            if ts >= pre_window + 4 and te <= t_len - 4 and float(np.sum(s[promo_col][ts - pre_window : ts])) == 0.0
        ]
        if not clean_runs:
            continue

        # Find matched control stores with NO promo during [ts-pre_window, te)
        valid_events: list[tuple[int, int, float, float]] = []
        for ts, te in clean_runs:
            ctrl_series_list = []
            for cid in store_ids:
                if cid == sid:
                    continue
                cs = store_data[cid]
                if float(np.sum(cs[promo_col][ts - pre_window : te])) == 0.0:
                    # Match on pre-window baseline volume similarity (within 50%)
                    ratio = float(np.mean(cs["units"][ts - pre_window : ts])) / max(
                        float(np.mean(s["units"][ts - pre_window : ts])), 1.0
                    )
                    if 0.65 <= ratio <= 1.50:
                        ctrl_series_list.append(cs["units"])
            if len(ctrl_series_list) < 3:
                continue
            ctrl_avg = np.mean(np.stack(ctrl_series_list, axis=0), axis=0)
            did = compute_did_lift(s["units"], ctrl_avg, event_start=ts, event_end=te, pre_window=pre_window)
            valid_events.append((ts, te, did.total_lift, did.standard_error))

        if not valid_events:
            continue

        # Fit single-store time-series zero-shot (NO access to other stores!)
        t0 = time.perf_counter()
        media = {c: s[c] for c in ("deal_B", "deal_C", "deal_S") if float(np.sum(s[c])) > 0}
        if promo_col not in media:
            continue
        wrapper.fit_arrays(y=s["units"], media=media, prices={"log_price": s["log_price"]})

        spend_mat = np.column_stack([media[c] for c in media])
        promo_idx = list(media.keys()).index(promo_col)

        for idx_ev, (ts, te, did_tot, did_se) in enumerate(valid_events):
            if len(did_lifts) >= max_events:
                break
            # Promo lift = Y_obs - Y(do(promo=0)) = -do(multiplier=0.0)
            est = wrapper.do(promo_col, ts, te, multiplier=0.0)
            pred_lift = -est.mean_lift
            ci90_lift = (-est.ci90[1], -est.ci90[0])
            ridge_pred = -_ridge_adstock_predict_lift(s["units"], spend_mat, promo_idx, ts, te, multiplier=0.0)

            did_lifts.append(did_tot)
            pfn_lifts.append(pred_lift)
            pfn_lo90.append(ci90_lift[0])
            pfn_hi90.append(ci90_lift[1])
            ridge_lifts.append(ridge_pred)

            # Anchor test: if this store has >= 2 clean events, anchor on event 0 and re-eval event 1+
            if idx_ev == 0 and len(valid_events) >= 2:
                ts_next, te_next, did_next, _ = valid_events[1]
                before_next = -wrapper.do(promo_col, ts_next, te_next, multiplier=0.0).mean_lift
                # Pass event 0 DiD as holdout anchor (do(promo=0) delta = -did_tot)
                wrapper.add_anchor(promo_col, ts, te, lift_hat=-did_tot, lift_se=max(did_se, 1.0), multiplier=0.0)
                after_next = -wrapper.do(promo_col, ts_next, te_next, multiplier=0.0).mean_lift
                anc_before_err.append(abs(before_next - did_next))
                anc_after_err.append(abs(after_next - did_next))
                # Re-fit cleanly without anchor for remaining unanchored event logging
                wrapper.fit_arrays(y=s["units"], media=media, prices={"log_price": s["log_price"]})

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    pfn_align = evaluate_promo_alignment(np.asarray(pfn_lifts), np.asarray(did_lifts))
    ridge_align = evaluate_promo_alignment(np.asarray(ridge_lifts), np.asarray(did_lifts))
    cov90 = empirical_coverage(np.asarray(did_lifts), np.asarray(pfn_lo90), np.asarray(pfn_hi90)) if did_lifts else 0.0

    return {
        "checkpoint": str(checkpoint_path),
        "step": int(ckpt.get("step", -1)),
        "dataset": str(movement_csv),
        "promo_col": promo_col,
        "num_stores_aligned": len(store_data),
        "num_weeks_aligned": t_len,
        "num_events": len(did_lifts),
        "pfn": {**pfn_align, "cov90": cov90},
        "ridge_adstock": ridge_align,
        "anchor_next_event_mae_before": float(np.mean(anc_before_err)) if anc_before_err else None,
        "anchor_next_event_mae_after": float(np.mean(anc_after_err)) if anc_after_err else None,
        "num_anchor_pairs": len(anc_before_err),
        "mean_store_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Dominick's Finer Foods DiD benchmark.")
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--movement-csv", type=str, default="data/dominicks/wsoa.csv")
    parser.add_argument("--promo-col", type=str, default="deal_S", choices=["deal_S", "deal_B", "deal_C"])
    parser.add_argument("--top-upcs", type=int, default=5, help="Restrict to top-K highest-volume UPCs (0 = all).")
    parser.add_argument("--promo-agg", type=str, default="share", choices=["share", "any"])
    parser.add_argument("--max-events", type=int, default=40)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args(argv)

    report = run_tier2_dominicks_benchmark(
        checkpoint_path=args.checkpoint,
        movement_csv=args.movement_csv,
        promo_col=args.promo_col,
        max_events=args.max_events,
        top_upcs=args.top_upcs if args.top_upcs > 0 else None,
        promo_agg=args.promo_agg,
        device=args.device,
    )
    pm = report["pfn"]
    rm = report["ridge_adstock"]
    print(
        f"Tier 2 Dominick's DiD | step={report['step']} | promo={report['promo_col']} | "
        f"stores={report['num_stores_aligned']} weeks={report['num_weeks_aligned']} events={report['num_events']}"
    )
    print(
        f"  PFN   r={pm['pearson_r']:+.3f} | sign={pm['sign_agreement']*100:.1f}% | "
        f"MAE={pm['mae']:.1f} | cov90={pm['cov90']*100:.1f}% | lat={report['mean_store_latency_ms']:.1f}ms/store"
    )
    print(
        f"  Ridge r={rm['pearson_r']:+.3f} | sign={rm['sign_agreement']*100:.1f}% | MAE={rm['mae']:.1f}"
    )
    if report["num_anchor_pairs"]:
        print(
            f"  Anchor Next-Event MAE ({report['num_anchor_pairs']} stores): "
            f"{report['anchor_next_event_mae_before']:.1f} -> {report['anchor_next_event_mae_after']:.1f}"
        )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
