"""Infinite synthetic stream training loop with replay mixing and multi-worker prefetching."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.training.curriculum import PriorCurriculum
from marketcausal_pfn.training.loader import MultiWorkerBatchLoader


@dataclass
class TrainConfig:
    """Training hyperparameters matching the engineering specification."""

    total_steps: int = 62_500  # 2,000,000 episodes / batch_size 32
    batch_size: int = 32
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 1e-2
    warmup_steps: int = 1_000
    grad_clip: float = 1.0
    crps_weight: float = 0.05
    log_every: int = 50
    save_every: int = 5_000
    num_workers: int = 0
    prefetch_factor: int = 2
    replay: bool = True
    calibrate_borders: bool = True
    border_calib_episodes: int = 128
    config_dir: str = "configs"
    output_dir: str = "checkpoints"
    seed: int = 42
    device: str = "auto"
    precision: str = "auto"  # "auto", "bf16", "fp16", or "fp32"
    use_bf16: bool = True  # Kept for backward compatibility when precision="auto"
    resume: str = ""  # Optional checkpoint path to resume training from
    multi_gpu: bool = False  # Wrap forward with nn.DataParallel when >1 CUDA device available
    anchor_encoder_version: str = "v1"  # "v1" (legacy) or "v2_precision" (bounded precision gate)
    anchor_se_scale: float = 0.25
    tiny: bool = False


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _resolve_precision(precision: str, device: torch.device, use_bf16: bool = True) -> tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, amp_dtype, use_grad_scaler) safe for T4 (fp16) and A100+ (bf16)."""
    if device.type != "cuda":
        return False, torch.float32, False
    p = precision.lower()
    if p == "fp32":
        return False, torch.float32, False
    if p == "fp16":
        return True, torch.float16, True
    if p == "bf16":
        return True, torch.bfloat16, False
    # auto: pick bf16 on Ampere+ (compute capability >= 8.0), fp16+GradScaler on T4/Volta/Turing
    if use_bf16 and torch.cuda.get_device_capability(device)[0] >= 8:
        return True, torch.bfloat16, False
    return True, torch.float16, True


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    progress = min(1.0, (step - warmup) / float(max(total_steps - warmup, 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def save_checkpoint(
    path: Path,
    model: MarketCausalPFN,
    optimizer: AdamW,
    step: int,
    train_cfg: TrainConfig,
    last_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "last_loss": last_loss,
            "model_config": asdict(model.cfg),
            "train_config": asdict(train_cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def _calibrate_riemann_borders(
    model: MarketCausalPFN,
    curriculum: PriorCurriculum,
    num_episodes: int,
    seed: int,
) -> None:
    """Fit balanced quantile borders across all curriculum stages before training starts."""
    from marketcausal_pfn.model.riemann_head import RiemannDistributionHead
    from marketcausal_pfn.scm_prior.generator import SyntheticSCMGenerator

    samples: list[np.ndarray] = []
    unique_cfgs = curriculum.all_unique_configs()
    per_cfg = max(8, num_episodes // max(len(unique_cfgs), 1))
    for i, pcfg in enumerate(unique_cfgs):
        gen = SyntheticSCMGenerator(pcfg, seed=seed + 10_000 + i)
        for _ in range(per_cfg):
            ep = gen.sample_episode()
            samples.append(ep["targets"])  # type: ignore[arg-type]
    all_y = np.concatenate(samples)
    borders = RiemannDistributionHead.fit_borders_from_samples(all_y, num_buckets=model.head.num_buckets)
    model.head.set_borders(borders)
    print(
        f"[borders] calibrated {model.head.num_buckets} quantile buckets "
        f"over [{float(borders[0]):.3f}, {float(borders[-1]):.3f}] from {all_y.size} queries"
    )


def train(cfg: TrainConfig) -> dict[str, float]:
    """Run training over an infinite on-the-fly stream of synthetic marketing SCMs."""
    torch.manual_seed(cfg.seed)
    device = _resolve_device(cfg.device)
    amp_enabled, amp_dtype, use_scaler = _resolve_precision(cfg.precision, device, cfg.use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model_cfg = ModelConfig.tiny() if cfg.tiny else ModelConfig()
    model_cfg.anchor_encoder_version = cfg.anchor_encoder_version
    model_cfg.anchor_se_scale = cfg.anchor_se_scale
    start_step = 0
    resume_ckpt = None
    if cfg.resume:
        resume_path = Path(cfg.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model_cfg = ModelConfig(**resume_ckpt["model_config"])
        start_step = int(resume_ckpt.get("step", 0))

    model = MarketCausalPFN(model_cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    curriculum = PriorCurriculum.default_from_dir(cfg.config_dir, replay=cfg.replay)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        print(f"[resume] loaded {cfg.resume} at step={start_step}/{cfg.total_steps}")
    elif cfg.calibrate_borders:
        _calibrate_riemann_borders(model, curriculum, cfg.border_calib_episodes, cfg.seed)

    rng = np.random.default_rng(cfg.seed)
    # Pre-sample the per-step curriculum configs (with replay mixing) for deterministic prefetching
    primary_names: list[str] = []
    cfg_dicts: list[dict[str, object]] = []
    for step in range(cfg.total_steps):
        primary_names.append(curriculum.config_for_step(step, cfg.total_steps).name)
        sampled = curriculum.sample_config_for_step(step, cfg.total_steps, rng)
        cfg_dicts.append(sampled.to_dict())

    if start_step >= cfg.total_steps:
        print(f"[resume] start_step={start_step} >= total_steps={cfg.total_steps}; nothing to do.")
        return {
            "initial_loss": float(resume_ckpt.get("last_loss", 0.0)) if resume_ckpt else 0.0,
            "final_loss": float(resume_ckpt.get("last_loss", 0.0)) if resume_ckpt else 0.0,
            "mean_loss": float(resume_ckpt.get("last_loss", 0.0)) if resume_ckpt else 0.0,
            "num_parameters": float(model.num_parameters()),
        }

    use_dp = cfg.multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1
    forward_model: torch.nn.Module = torch.nn.DataParallel(model) if use_dp else model

    model.train()
    active_stage_name = primary_names[start_step]
    losses: list[float] = []
    t0 = time.perf_counter()

    prec_label = "fp32" if not amp_enabled else ("bf16" if amp_dtype == torch.bfloat16 else "fp16+scaler")
    dp_label = f"dp({torch.cuda.device_count()})" if use_dp else "single"
    print(
        f"[train] device={device} parallel={dp_label} precision={prec_label} replay={cfg.replay} "
        f"workers={cfg.num_workers} params={model.num_parameters():,} "
        f"steps={start_step}->{cfg.total_steps} batch={cfg.batch_size}"
    )

    with MultiWorkerBatchLoader(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        prefetch_factor=cfg.prefetch_factor,
        base_seed=cfg.seed + start_step,
    ) as loader:
        for offset, batch in enumerate(loader.iter_batches(cfg_dicts[start_step:])):
            step = start_step + offset
            if primary_names[step] != active_stage_name:
                active_stage_name = primary_names[step]
                print(f"[curriculum] step={step} primary stage switched to {active_stage_name}")

            lr_now = _cosine_lr(step, cfg.total_steps, cfg.lr, cfg.warmup_steps, cfg.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = forward_model(
                    x_obs=batch.x_obs,
                    x_mask=batch.x_mask,
                    t_mask=batch.t_mask,
                    v_type=batch.v_type,
                    queries=batch.queries,
                    anchors=batch.anchors,
                    anchor_mask=batch.anchor_mask,
                )
            # Always evaluate Riemann NLL/CRPS strictly in fp32 outside autocast
            loss = model.head.loss(logits.float(), batch.targets.float(), crps_weight=cfg.crps_weight)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            loss_val = float(loss.detach().cpu().item())
            losses.append(loss_val)

            if (step + 1) % cfg.log_every == 0 or offset == 0 or (step + 1) == cfg.total_steps:
                elapsed = time.perf_counter() - t0
                eps_per_sec = ((offset + 1) * cfg.batch_size) / max(elapsed, 1e-6)
                print(
                    f"step={step + 1}/{cfg.total_steps} stage={active_stage_name} "
                    f"loss={loss_val:.4f} lr={lr_now:.2e} eps/s={eps_per_sec:.2f}"
                )

            if cfg.save_every > 0 and (step + 1) % cfg.save_every == 0:
                ckpt_path = Path(cfg.output_dir) / f"marketcausal_step_{step + 1}.pt"
                save_checkpoint(ckpt_path, model, optimizer, step + 1, cfg, loss_val)
                save_checkpoint(Path(cfg.output_dir) / "marketcausal_latest.pt", model, optimizer, step + 1, cfg, loss_val)

    final_path = Path(cfg.output_dir) / "marketcausal_latest.pt"
    save_checkpoint(final_path, model, optimizer, cfg.total_steps, cfg, losses[-1])
    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "mean_loss": float(sum(losses) / len(losses)),
        "num_parameters": float(model.num_parameters()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train MarketCausal-PFN on synthetic SCM streams.")
    parser.add_argument("--steps", type=int, default=62_500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--num-workers", type=int, default=0, help="CPU worker processes for SCM prefetching.")
    parser.add_argument("--no-replay", action="store_true", help="Disable curriculum replay mixing.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
        help="Mixed precision mode (auto selects fp16+GradScaler on T4, bf16 on A100+).",
    )
    parser.add_argument("--resume", type=str, default="", help="Optional path to checkpoint .pt to resume from.")
    parser.add_argument("--multi-gpu", action="store_true", help="Use nn.DataParallel across multiple CUDA GPUs (e.g., Kaggle T4 x2).")
    parser.add_argument(
        "--anchor-encoder",
        type=str,
        default="v1",
        choices=["v1", "v2_precision"],
        help="AnchorEncoder architecture: v1 (legacy log SE) or v2_precision (bounded precision gate).",
    )
    parser.add_argument(
        "--anchor-se-scale",
        type=float,
        default=0.25,
        help="Reference SE scale (normalized IQR units) for v2_precision AnchorEncoder.",
    )
    parser.add_argument("--tiny", action="store_true", help="Use tiny model preset (CPU smoke test).")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast 5-step CPU smoke test.")
    args = parser.parse_args(argv)

    if args.smoke_test:
        cfg = TrainConfig(
            total_steps=5,
            batch_size=4,
            warmup_steps=1,
            log_every=1,
            save_every=0,
            num_workers=0,
            replay=not args.no_replay,
            config_dir=args.config_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            device="cpu",
            precision="fp32",
            use_bf16=False,
            anchor_encoder_version=args.anchor_encoder,
            anchor_se_scale=args.anchor_se_scale,
            tiny=True,
        )
    else:
        cfg = TrainConfig(
            total_steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_steps=args.warmup_steps,
            log_every=args.log_every,
            save_every=args.save_every,
            num_workers=args.num_workers,
            replay=not args.no_replay,
            config_dir=args.config_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            device=args.device,
            precision=args.precision,
            resume=args.resume,
            multi_gpu=args.multi_gpu,
            anchor_encoder_version=args.anchor_encoder,
            anchor_se_scale=args.anchor_se_scale,
            tiny=args.tiny,
        )

    metrics = train(cfg)
    print(f"[done] metrics={metrics}")


if __name__ == "__main__":
    main()
