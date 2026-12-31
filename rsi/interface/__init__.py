"""Layer 1 (L1): Zero-internal-dependency contracts, immutable models, and ComponentRegistry.

Follows the 4-layer strict acyclic dependency architecture (inspired by CANNBot-RSI):
  L1: rsi/interface/     (ZERO internal imports from L2/L3/L4)
  L2: rsi/components/ & rsi/evolution/ (depend ONLY on L1 protocols & models)
  L3: rsi/domains/ & rsi/backends/ & rsi/eval/ (domain implementations)
  L4: rsi/cli/ & rsi/run_rsi.py (pure Composition Root wiring ComponentRegistry)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable


# ==============================================================================
# Immutable Cross-Layer Iteration Models (Zero Internal Imports)
# ==============================================================================


@dataclass(frozen=True)
class BudgetGuardrail:
    """Hard resource & iteration limits enforced by the L2 Evolution Kernel."""

    max_generations: int = 40
    batch_size: int = 5
    max_total_evaluations: int = 500
    max_dedup_retries: int = 16
    meta_interval: int = 8
    host_launch_ratio_cap: float = 0.05


@dataclass(frozen=True)
class SearchStrategySpec:
    """Evolvable search-strategy configuration (EvoX-style meta-evolution target).

    Unlike hard-coded scalar exploration ratios, this entire strategy specification
    is versioned, evaluated via difficulty-weighted progress J(S|D), and hot-swapped
    by Meta-RSI when search progress stalls.
    """

    strategy_id: str = "strat_v0_balanced"
    num_islands: int = 4
    migration_interval: int = 6
    migration_count: int = 1
    # AdaEvolve G(t) adaptive exploration bounds
    ada_rho: float = 0.70
    explore_min: float = 0.12
    explore_max: float = 0.78
    ucb_c: float = 1.15
    stagnation_threshold: float = 0.0025
    # ShinkaEvolve stepping-stone parent sampling exponents
    fitness_rank_alpha: float = 1.15
    scarcity_beta: float = 0.85
    inspiration_count: int = 2
    # Universal operator vs structured specialization mix
    universal_op_prob: float = 0.45
    crossover_prob: float = 0.25
    prune_prob: float = 0.18
    pivot_prob: float = 0.12

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetaScratchpad:
    """ShinkaEvolve-style 3-layer online knowledge diffusion scratchpad."""

    epoch: int
    individual_summaries: Tuple[str, ...] = ()
    global_insights: Tuple[str, ...] = ()
    implementation_recommendations: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "individual_summaries": list(self.individual_summaries),
            "global_insights": list(self.global_insights),
            "implementation_recommendations": list(self.implementation_recommendations),
        }


@dataclass(frozen=True)
class KnowledgeObservation:
    """Immutable content-addressed raw observation (CANNBot-RSI Provenance axiom)."""

    obs_hash: str
    root_cause_tag: str
    genome_id: str
    paradigm: str
    gpu_profile: str
    backend_name: str
    passed: bool
    deadlock_cycle: Tuple[str, ...] = ()
    spec_tags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SuiteFreezeSnapshot:
    """Immutable snapshot locking active evaluation cases within an RQGM epoch."""

    suite_epoch: int
    case_ids: Tuple[str, ...]
    suite_hash: str


@dataclass(frozen=True)
class CasPromotionRecord:
    """Content-addressed atomic promotion record for verified Pareto winners."""

    promotion_id: str
    content_hash: str
    genome_id: str
    suite_hash: str
    ood_passed: bool
    objectives: Tuple[float, float, float]
    artifact_paths: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==============================================================================
# L1 Protocols (Dependency Inversion Contracts)
# ==============================================================================


@runtime_checkable
class FingerprintDeduplicatorProtocol(Protocol):
    """Zero-GPU pre-evaluation canonical code/IR/PTX fingerprint deduplicator."""

    def compute_fingerprint(self, genome: Any) -> str: ...
    def is_duplicate(self, fingerprint: str) -> bool: ...
    def register(self, fingerprint: str, genome_id: str) -> None: ...
    def stats(self) -> Dict[str, int]: ...


@runtime_checkable
class LineageStoreProtocol(Protocol):
    """Relational SQLite lineage store with CTE queries & cross-session warm-start."""

    def record_node(self, record: Any, island_id: int, fingerprint: str) -> None: ...
    def query_sibling_failures(self, parent_id: str, limit: int = 5) -> List[Dict[str, Any]]: ...
    def query_top_warmstart_exemplars(self, gpu_profile: str, limit: int = 5) -> List[Dict[str, Any]]: ...
    def count_nodes(self) -> int: ...


@runtime_checkable
class KnowledgeRefineryProtocol(Protocol):
    """Dual-witness, provenance-chained, refutation-first knowledge refinery."""

    def ingest_evaluation(self, record: Any) -> None: ...
    def retrieve_conditional_cards(
        self, root_causes: List[str], bottlenecks: List[str]
    ) -> List[Dict[str, Any]]: ...
    def established_laws(self) -> List[Dict[str, Any]]: ...
    def summary_stats(self) -> Dict[str, Any]: ...
    def export_state(self) -> Dict[str, Any]: ...


@runtime_checkable
class EvaluatorProtocol(Protocol):
    """Immutable evaluation harness with epoch Suite Freeze and Blind OOD regression."""

    def freeze_suite(self) -> SuiteFreezeSnapshot: ...
    def evaluate(self, genome: Any) -> Any: ...
    def evaluate_blind_ood(self, genome: Any) -> Dict[str, Any]: ...
    def active_case_ids(self) -> List[str]: ...
    def add_adversarial_case(self, case: Any) -> Tuple[bool, str]: ...


@runtime_checkable
class CasStoreProtocol(Protocol):
    """Content-addressed storage for atomic artifact promotion & rollback."""

    def promote(
        self,
        genome: Any,
        record: Any,
        suite_snapshot: SuiteFreezeSnapshot,
        ood_report: Dict[str, Any],
    ) -> Optional[CasPromotionRecord]: ...
    def promoted_records(self) -> List[CasPromotionRecord]: ...


# ==============================================================================
# Global ComponentRegistry (L1 Composition Mechanism)
# ==============================================================================


class ComponentRegistry:
    """Typed service locator enabling strict L2 <- L1 dependency inversion."""

    def __init__(self) -> None:
        self._components: Dict[str, Any] = {}

    def register(self, key: str, component: Any) -> None:
        self._components[key] = component

    def get(self, key: str) -> Any:
        if key not in self._components:
            raise KeyError(f"Component '{key}' is not registered in ComponentRegistry.")
        return self._components[key]

    def has(self, key: str) -> bool:
        return key in self._components

    def keys(self) -> List[str]:
        return sorted(self._components.keys())
