"""MarketCausal-PFN: Synthetically trained Marketing Causal Foundation Model."""

from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig

__all__ = [
    "MarketCausalPFN",
    "MarketCausalPFNInference",
    "ModelConfig",
]
__version__ = "0.1.0"
