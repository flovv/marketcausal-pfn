"""MarketCausal-PFN: Synthetically trained Marketing Causal Foundation Model."""

from marketcausal_pfn.mcp_server import MarketCausalToolService
from marketcausal_pfn.model.inference import MarketCausalPFNInference
from marketcausal_pfn.model.network import MarketCausalPFN, ModelConfig
from marketcausal_pfn.optimizer import BudgetOptimizationResult, ChannelAllocation, optimize_budget_allocation

__all__ = [
    "BudgetOptimizationResult",
    "ChannelAllocation",
    "MarketCausalPFN",
    "MarketCausalPFNInference",
    "MarketCausalToolService",
    "ModelConfig",
    "optimize_budget_allocation",
]
__version__ = "0.1.0"
