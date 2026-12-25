"""3-phase curriculum scheduler with replay mixing to prevent catastrophic forgetting."""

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
    replay_probs: tuple[float, ...] = ()  # Probabilities over earlier stages (aligned with sorted stages)


class PriorCurriculum:
    """Selects the active synthetic SCM prior across training phases with optional replay.

    Default schedule:
      - Phase 1 (0-20%):   100% prior_v1_clean.yaml
      - Phase 2 (20-70%):  85% prior_v2_realistic.yaml + 15% replay prior_v1_clean.yaml
      - Phase 3 (70-100%): 75% prior_v3_adversarial.yaml + 15% prior_v2 + 10% prior_v1
    """

    def __init__(self, stages: list[CurriculumStage]) -> None:
        if not stages:
            raise ValueError("Curriculum must contain at least one stage.")
        self.stages = sorted(stages, key=lambda s: s.start_frac)

    @classmethod
    def default_from_dir(cls, config_dir: str | Path = "configs", replay: bool = True) -> PriorCurriculum:
        d = Path(config_dir)
        v1 = PriorConfig.from_yaml(d / "prior_v1_clean.yaml")
        v2 = PriorConfig.from_yaml(d / "prior_v2_realistic.yaml")
        v3 = PriorConfig.from_yaml(d / "prior_v3_adversarial.yaml")
        if replay:
            return cls(
                [
                    CurriculumStage(0.0, 0.20, v1, replay_probs=(1.0,)),
                    CurriculumStage(0.20, 0.70, v2, replay_probs=(0.15, 0.85)),
                    CurriculumStage(0.70, 1.01, v3, replay_probs=(0.10, 0.15, 0.75)),
                ]
            )
        return cls(
            [
                CurriculumStage(0.0, 0.20, v1),
                CurriculumStage(0.20, 0.70, v2),
                CurriculumStage(0.70, 1.01, v3),
            ]
        )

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
        """Sample a PriorConfig using replay mixing weights when configured."""
        idx = self.stage_index_for_step(step, total_steps)
        stage = self.stages[idx]
        if not stage.replay_probs:
            return stage.config
        probs = np.asarray(stage.replay_probs, dtype=np.float64)
        probs = probs / probs.sum()
        chosen = int(rng.choice(len(probs), p=probs))
        return self.stages[min(chosen, len(self.stages) - 1)].config
