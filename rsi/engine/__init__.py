"""Dual-loop RSI engine: MAP-Elites Pareto archive, causal proposer, and meta-evolver."""
from rsi.engine.archive import ParetoMapElitesArchive, compute_hypervolume_3d
from rsi.engine.meta_evolver import MetaEvolver
from rsi.engine.proposer import CausalEvolutionProposer, LLMProposerAdapter
from rsi.engine.runner import RsiConfig, RsiRunner

__all__ = [
    "CausalEvolutionProposer",
    "LLMProposerAdapter",
    "MetaEvolver",
    "ParetoMapElitesArchive",
    "RsiConfig",
    "RsiRunner",
    "compute_hypervolume_3d",
]
