"""Zero-shot inference API: fit(df) -> do() & response_curves() & anchor calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.scm_prior.generator import (
    ROLE_CONTROL,
    ROLE_MEDIA,
    ROLE_PRICE,
    ROLE_TARGET,
    normalize_spend_channel,
    robust_target_stats,
)


@dataclass
class InterventionEstimate:
    """Posterior predictive summary for a single do-intervention query."""

    channel: str
    t_start: int
    t_end: int
    multiplier: float
    mean_lift: float
    ci50: tuple[float, float]
    ci90: tuple[float, float]


class MarketCausalPFNInference:
    """Stateful zero-shot wrapper around a trained MarketCausalPFN checkpoint."""

    def __init__(self, model: MarketCausalPFN, device: str | torch.device = "cpu") -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)

        self._fitted = False
        self._num_steps = 0
        self._y_iqr = 1.0
        self._channel_to_var: dict[str, int] = {}
        self._anchors: list[tuple[int, float, float, float, float, float]] = []
        self._x_obs: torch.Tensor | None = None
        self._x_mask: torch.Tensor | None = None
        self._t_mask: torch.Tensor | None = None
        self._v_type: torch.Tensor | None = None
        self._memory: torch.Tensor | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> MarketCausalPFNInference:
        """Load a trained MarketCausalPFN checkpoint directly for zero-shot inference."""
        ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
        model_cfg = ModelConfig(**ckpt["model_config"])
        model = MarketCausalPFN(model_cfg)
        state = ckpt["model_state_dict"]
        if any(k.startswith("module.") for k in state):
            state = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(state)
        return cls(model, device=device)

    def fit_arrays(
        self,
        y: np.ndarray,
        media: dict[str, np.ndarray],
        controls: dict[str, np.ndarray] | None = None,
        prices: dict[str, np.ndarray] | None = None,
    ) -> MarketCausalPFNInference:
        """Prepare observational context and encode it once into axial memory."""
        controls = controls or {}
        prices = prices or {}

        y_arr = np.asarray(y, dtype=np.float32)
        t = len(y_arr)
        self._num_steps = t
        y_med, y_iqr = robust_target_stats(y_arr)
        self._y_iqr = y_iqr

        cols: list[np.ndarray] = [np.clip((y_arr - y_med) / y_iqr, -10.0, 10.0).astype(np.float32)]
        roles: list[int] = [ROLE_TARGET]
        self._channel_to_var = {}

        for name, arr in media.items():
            s_norm, _ = normalize_spend_channel(np.asarray(arr, dtype=np.float32))
            self._channel_to_var[name] = len(cols)
            cols.append(s_norm)
            roles.append(ROLE_MEDIA)

        for _, arr in controls.items():
            c = np.asarray(arr, dtype=np.float32)
            c_norm = (c - np.nanmean(c)) / (np.nanstd(c) + 1e-6)
            cols.append(np.clip(c_norm, -6.0, 6.0).astype(np.float32))
            roles.append(ROLE_CONTROL)

        for name, arr in prices.items():
            p = np.asarray(arr, dtype=np.float32)
            p_norm = (p - np.nanmean(p)) / (np.nanstd(p) + 1e-6)
            self._channel_to_var[name] = len(cols)
            cols.append(np.clip(p_norm, -6.0, 6.0).astype(np.float32))
            roles.append(ROLE_PRICE)

        mat = np.stack(cols, axis=-1)  # [T, V]
        obs_mask = np.isfinite(mat)
        mat = np.where(obs_mask, mat, 0.0)

        self._x_obs = torch.from_numpy(mat).unsqueeze(0).to(self.device)
        self._x_mask = torch.from_numpy(obs_mask).unsqueeze(0).to(self.device)
        self._t_mask = torch.ones((1, t), dtype=torch.bool, device=self.device)
        self._v_type = torch.tensor(roles, dtype=torch.long, device=self.device).unsqueeze(0)
        self._anchors = []
        self._recompute_memory()
        self._fitted = True
        return self

    def fit(
        self,
        df,  # polars or pandas DataFrame
        target_col: str,
        media_cols: Sequence[str],
        control_cols: Sequence[str] = (),
        price_cols: Sequence[str] = (),
    ) -> MarketCausalPFNInference:
        """Fit zero-shot context from a Polars or pandas DataFrame."""
        def _col(name: str) -> np.ndarray:
            return np.asarray(df[name].to_numpy(), dtype=np.float32)

        return self.fit_arrays(
            y=_col(target_col),
            media={c: _col(c) for c in media_cols},
            controls={c: _col(c) for c in control_cols},
            prices={c: _col(c) for c in price_cols},
        )

    def add_anchor(
        self,
        channel: str,
        t_start: int,
        t_end: int,
        lift_hat: float,
        lift_se: float,
        multiplier: float = 0.0,
    ) -> MarketCausalPFNInference:
        """Condition the encoder in-context on an experimental lift measurement."""
        if not self._fitted:
            raise RuntimeError("Call fit() before add_anchor().")
        if channel not in self._channel_to_var:
            raise KeyError(f"Unknown channel/lever: {channel}")
        denom = float(max(self._num_steps - 1, 1))
        win_len = float(max(1, t_end - t_start))
        var_idx = self._channel_to_var[channel]
        self._anchors.append(
            (
                var_idx,
                t_start / denom,
                max(t_end - 1, t_start) / denom,
                float(multiplier),
                lift_hat / (win_len * self._y_iqr),
                max(lift_se / (win_len * self._y_iqr), 1e-4),
            )
        )
        self._recompute_memory()
        return self

    @torch.no_grad()
    def _recompute_memory(self) -> None:
        assert self._x_obs is not None and self._x_mask is not None
        assert self._t_mask is not None and self._v_type is not None
        if self._anchors:
            anc = torch.tensor(self._anchors, dtype=torch.float32, device=self.device).unsqueeze(0)
            anc_mask = torch.ones((1, len(self._anchors)), dtype=torch.bool, device=self.device)
        else:
            anc, anc_mask = None, None
        self._memory = self.model.encode(
            self._x_obs,
            self._x_mask,
            self._t_mask,
            self._v_type,
            anchors=anc,
            anchor_mask=anc_mask,
        )

    @torch.no_grad()
    def do(
        self,
        channel: str,
        t_start: int,
        t_end: int,
        multiplier: float,
    ) -> InterventionEstimate:
        """Estimate zero-shot incremental lift distribution for do(S_{k, t_start:t_end} = m * S)."""
        res = self.do_batch([(channel, t_start, t_end, multiplier)])
        return res[0]

    @torch.no_grad()
    def do_batch(
        self,
        queries: Sequence[tuple[str, int, int, float]],
    ) -> list[InterventionEstimate]:
        """Batch interventional query evaluation in a single decoder forward pass."""
        if not self._fitted or self._memory is None:
            raise RuntimeError("Call fit() before do()/do_batch().")
        assert self._t_mask is not None and self._v_type is not None

        denom = float(max(self._num_steps - 1, 1))
        rows = []
        for ch, ts, te, mult in queries:
            if ch not in self._channel_to_var:
                raise KeyError(f"Unknown channel/lever: {ch}")
            rows.append([self._channel_to_var[ch], ts / denom, max(te - 1, ts) / denom, float(mult)])

        q_tensor = torch.tensor(rows, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.model.decode_queries(self._memory, self._t_mask, self._v_type, q_tensor)[0]
        mean = self.model.head.mean(logits).cpu().numpy() * self._y_iqr
        lo50, hi50 = self.model.head.credible_interval(logits, level=0.50)
        lo90, hi90 = self.model.head.credible_interval(logits, level=0.90)

        win_lens = np.array([max(1, te - ts) for _, ts, te, _ in queries], dtype=np.float32)
        scales = win_lens * self._y_iqr

        out: list[InterventionEstimate] = []
        for i, (ch, ts, te, mult) in enumerate(queries):
            s_i = float(scales[i])
            out.append(
                InterventionEstimate(
                    channel=ch,
                    t_start=ts,
                    t_end=te,
                    multiplier=float(mult),
                    mean_lift=float(mean[i] * win_lens[i]),
                    ci50=(float(lo50[i].item() * s_i), float(hi50[i].item() * s_i)),
                    ci90=(float(lo90[i].item() * s_i), float(hi90[i].item() * s_i)),
                )
            )
        return out

    def response_curves(
        self,
        channel: str,
        t_start: int | None = None,
        t_end: int | None = None,
        multipliers: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    ) -> list[InterventionEstimate]:
        """Compute marginal response curve across spend multipliers."""
        ts = 0 if t_start is None else t_start
        te = min(self._num_steps, ts + 4) if t_end is None else t_end
        return self.do_batch([(channel, ts, te, float(m)) for m in multipliers])


# Ergonomic alias used in README / Hugging Face / R reticulate examples
MarketCausalPredictor = MarketCausalPFNInference

