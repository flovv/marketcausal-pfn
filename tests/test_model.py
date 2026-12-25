"""Unit tests for MarketCausal-PFN architecture, permutation invariance, and Riemann head."""

from __future__ import annotations

import numpy as np
import torch

from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.model.riemann_head import RiemannDistributionHead
from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.generator import SyntheticSCMGenerator


def test_channel_permutation_invariance() -> None:
    """Permuting channel columns + remapping query/anchor indices must preserve logits."""
    torch.manual_seed(0)
    model = MarketCausalPFN(ModelConfig.tiny())
    model.eval()

    cfg = PriorConfig(
        time_steps_min=32,
        time_steps_max=32,
        num_channels_min=4,
        num_channels_max=4,
        num_controls_min=0,
        num_controls_max=0,
        num_queries=6,
        anchor_episode_prob=1.0,
        max_anchors=2,
    )
    batch = SyntheticSCMGenerator(cfg, seed=99).sample_batch(batch_size=2)

    with torch.no_grad():
        logits_orig = model.forward_batch(batch)

    # Permute media columns [1, 2, 3, 4] -> [3, 1, 4, 2]
    perm = torch.tensor([0, 3, 1, 4, 2], dtype=torch.long)
    inv_perm = torch.argsort(perm)

    x_perm = batch.x_obs[:, :, perm]
    mask_perm = batch.x_mask[:, :, perm]
    v_perm = batch.v_type[:, perm]

    queries_perm = batch.queries.clone()
    queries_perm[:, :, 0] = inv_perm[queries_perm[:, :, 0].long()].float()

    anchors_perm = batch.anchors.clone()
    anc_valid = batch.anchor_mask
    anchors_perm[anc_valid, 0] = inv_perm[anchors_perm[anc_valid, 0].long()].float()

    with torch.no_grad():
        logits_perm = model(
            x_obs=x_perm,
            x_mask=mask_perm,
            t_mask=batch.t_mask,
            v_type=v_perm,
            queries=queries_perm,
            anchors=anchors_perm,
            anchor_mask=batch.anchor_mask,
        )

    assert torch.allclose(logits_orig, logits_perm, atol=1e-4, rtol=1e-4)


def test_anchor_mask_mixed_batch_no_nans() -> None:
    """Batch mixing episodes with and without anchors must remain finite."""
    torch.manual_seed(1)
    model = MarketCausalPFN(ModelConfig.tiny())
    cfg = PriorConfig(time_steps_min=24, time_steps_max=24, num_channels_min=3, num_channels_max=3, num_queries=4)
    batch = SyntheticSCMGenerator(cfg, seed=5).sample_batch(batch_size=3)
    batch.anchor_mask[0, :] = False
    batch.anchor_mask[1, 0] = True
    batch.anchor_mask[2, :] = True

    logits = model.forward_batch(batch)
    assert logits.isfinite().all()
    loss = model.head.loss(logits, batch.targets, crps_weight=0.1)
    assert loss.isfinite()


def test_riemann_head_quantiles_and_gaussian_mean() -> None:
    head = RiemannDistributionHead(d_model=16, num_buckets=200, border_min=-10.0, border_max=10.0)
    # Construct logits matching N(mean=1.5, std=0.8)
    centers = head.centers
    widths = head.widths
    log_dens = -0.5 * ((centers - 1.5) / 0.8) ** 2
    logits = (log_dens + torch.log(widths)).unsqueeze(0)

    mean_est = float(head.mean(logits).item())
    q10 = float(head.quantile(logits, 0.10).item())
    q50 = float(head.quantile(logits, 0.50).item())
    q90 = float(head.quantile(logits, 0.90).item())

    assert abs(mean_est - 1.5) < 0.05
    assert abs(q50 - 1.5) < 0.08
    assert q10 < q50 < q90


def test_default_model_footprint() -> None:
    model = MarketCausalPFN(ModelConfig())
    n_params = model.num_parameters()
    # Target specification: compact ~15-30M parameter foundation model
    assert 10_000_000 <= n_params <= 35_000_000, f"Unexpected param count: {n_params:,}"


def test_inference_wrapper_api() -> None:
    model = MarketCausalPFN(ModelConfig.tiny())
    wrapper = MarketCausalPFNInference(model, device="cpu")
    rng = np.random.default_rng(11)
    t = 40
    y = rng.normal(100.0, 15.0, size=t)
    media = {
        "search": rng.uniform(5.0, 20.0, size=t),
        "tv": rng.uniform(0.0, 50.0, size=t),
    }
    controls = {"price_idx": rng.normal(1.0, 0.1, size=t)}

    wrapper.fit_arrays(y=y, media=media, controls=controls)
    est = wrapper.do("search", t_start=10, t_end=14, multiplier=1.5)
    assert est.ci90[0] <= est.ci50[0] <= est.ci50[1] <= est.ci90[1]

    wrapper.add_anchor("search", t_start=4, t_end=8, lift_hat=12.0, lift_se=2.0)
    curve = wrapper.response_curves("search", multipliers=[0.0, 1.0, 2.0])
    assert len(curve) == 3
    assert all(np.isfinite(p.mean_lift) for p in curve)
