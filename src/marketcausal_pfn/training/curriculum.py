"""3-phase curriculum scheduler with replay + Brand KPI mixing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from marketcausal_pfn.scm_prior.config import PriorConfig


@dataclass(frozen=True)
class CurriculumStage:
    """Single curriculum stage bounded by normalized progress [start_frac, end_frac)."""

    start_frac: float
    end_frac: float
    config: PriorConfig
    mixture: tuple[tuple[PriorConfig, float], ...] = ()


class PriorCurriculum:
    """Selects the active synthetic SCM prior across training phases with replay + Brand KPI mixing.

    Default schedule (when ``prior_brand_kpi.yaml`` is present):
      - Phase 1 (0-20%):   100% prior_v1_clean
      - Phase 2 (20-70%):  70% prior_v2_realistic + 15% prior_v1_clean + 15% prior_brand_kpi
      - Phase 3 (70-100%): 60% prior_v3_adversarial + 15% prior_v2 + 10% prior_v1 + 15% prior_brand_kpi
    """

    def __init__(self, stages: list[CurriculumStage]) -> None:
        if not stages:
            raise ValueError("Curriculum must contain at least one stage.")
        self.stages = sorted(stages, key=lambda s: s.start_frac)

    @classmethod
    def default_from_dir(
        cls,
        config_dir: str | Path = "configs",
        replay: bool = True,
        include_brand_kpi: bool = True,
        include_retail_promo: bool = True,
    ) -> PriorCurriculum:
        d = Path(config_dir)
        v1 = PriorConfig.from_yaml(d / "prior_v1_clean.yaml")
        v2 = PriorConfig.from_yaml(d / "prior_v2_realistic.yaml")
        v3 = PriorConfig.from_yaml(d / "prior_v3_adversarial.yaml")
        brand_path = d / "prior_brand_kpi.yaml"
        brand = PriorConfig.from_yaml(brand_path) if (include_brand_kpi and brand_path.exists()) else None
        retail_path = d / "prior_retail_promo.yaml"
        retail = PriorConfig.from_yaml(retail_path) if (include_retail_promo and retail_path.exists()) else None

        if replay:
            p2: list[tuple[PriorConfig, float]] = [(v1, 0.16)]
            p3: list[tuple[PriorConfig, float]] = [(v1, 0.12), (v2, 0.15)]
            extra_w = 0.0
            if brand is not None:
                p2.append((brand, 0.10))
                p3.append((brand, 0.10))
                extra_w += 0.10
            if retail is not None:
                p2.append((retail, 0.08))
                p3.append((retail, 0.08))
                extra_w += 0.08
            p2.append((v2, round(1.0 - 0.16 - extra_w, 4)))
            p3.append((v3, round(1.0 - 0.27 - extra_w, 4)))
            return cls(
                [
                    CurriculumStage(0.0, 0.20, v1, mixture=((v1, 1.0),)),
                    CurriculumStage(0.20, 0.70, v2, mixture=tuple(p2)),
                    CurriculumStage(0.70, 1.01, v3, mixture=tuple(p3)),
                ]
            )
        return cls(
            [
                CurriculumStage(0.0, 0.20, v1),
                CurriculumStage(0.20, 0.70, v2),
                CurriculumStage(0.70, 1.01, v3),
            ]
        )

    def all_unique_configs(self) -> list[PriorConfig]:
        """Return all distinct PriorConfigs referenced across stages and mixtures."""
        seen: dict[str, PriorConfig] = {}
        for stage in self.stages:
            seen.setdefault(stage.config.name, stage.config)
            for cfg, _ in stage.mixture:
                seen.setdefault(cfg.name, cfg)
        return list(seen.values())

    def stage_index_for_step(self, step: int, total_steps: int) -> int:
        frac = step / max(total_steps, 1)
        for idx, stage in enumerate(self.stages):
            if stage.start_frac <= frac < stage.end_frac:
                return idx
        return len(self.stages) - 1

    def config_for_step(self, step: int, total_steps: int) -> PriorConfig:
        """Return the primary stage PriorConfig for the given training step."""
        return self.stages[self.stage_index_for_step(step, total_steps)].config

    def sample_config_for_step(
        self,
        step: int,
        total_steps: int,
        rng: np.random.Generator,
    ) -> PriorConfig:
        """Sample a PriorConfig using stage mixture weights when configured."""
        idx = self.stage_index_for_step(step, total_steps)
        stage = self.stages[idx]
        if not stage.mixture:
            return stage.config
        probs = np.asarray([p for _, p in stage.mixture], dtype=np.float64)
        probs = probs / probs.sum()
        chosen = int(rng.choice(len(stage.mixture), p=probs))
        return stage.mixture[chosen][0]
