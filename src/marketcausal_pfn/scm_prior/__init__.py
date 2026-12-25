"""Synthetic Marketing SCM Prior Engine."""

from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.generator import (
    ROLE_CONTROL,
    ROLE_MEDIA,
    ROLE_PAD,
    ROLE_PRICE,
    ROLE_TARGET,
    EpisodeBatch,
    SyntheticSCMGenerator,
    normalize_spend_channel,
    robust_target_stats,
)
from marketcausal_pfn.scm_prior.interventions import exact_do_lift

__all__ = [
    "EpisodeBatch",
    "PriorConfig",
    "ROLE_CONTROL",
    "ROLE_MEDIA",
    "ROLE_PAD",
    "ROLE_PRICE",
    "ROLE_TARGET",
    "SyntheticSCMGenerator",
    "exact_do_lift",
    "normalize_spend_channel",
    "robust_target_stats",
]
