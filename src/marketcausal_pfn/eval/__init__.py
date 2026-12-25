"""3-Tier validation benchmarks and real public dataset loaders."""

from marketcausal_pfn.eval.datasets import (
    load_criteo_uplift_slice,
    load_dominicks_category,
    load_dunnhumby_weekly,
    load_hillstrom,
    load_mmm_stan_proxy,
)
from marketcausal_pfn.eval.rct_confound_bench import (
    RCTBiasSplit,
    ate_relative_error,
    compute_qini_score,
    create_confounded_rct_split,
    empirical_coverage,
)
from marketcausal_pfn.eval.retail_panel_bench import (
    DiDLiftResult,
    compute_did_lift,
    evaluate_promo_alignment,
)
from marketcausal_pfn.eval.semi_synthetic_bench import (
    SemiSyntheticCase,
    build_semi_synthetic_case,
    iroas_mape,
    true_case_lift,
)

__all__ = [
    "DiDLiftResult",
    "RCTBiasSplit",
    "SemiSyntheticCase",
    "ate_relative_error",
    "build_semi_synthetic_case",
    "compute_did_lift",
    "compute_qini_score",
    "create_confounded_rct_split",
    "empirical_coverage",
    "evaluate_promo_alignment",
    "iroas_mape",
    "load_criteo_uplift_slice",
    "load_dominicks_category",
    "load_dunnhumby_weekly",
    "load_hillstrom",
    "load_mmm_stan_proxy",
    "true_case_lift",
]
