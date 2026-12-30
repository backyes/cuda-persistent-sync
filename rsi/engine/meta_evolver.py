"""Outer-loop Meta-RSI: Hardware invariant distillation, adversarial test co-evolution, and policy evolution."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rsi.engine.archive import ParetoMapElitesArchive
from rsi.engine.proposer import CausalEvolutionProposer, OPERATOR_NAMES
from rsi.eval.evaluator import SingleGpuEvaluator
from rsi.eval.torture_suite import build_adversarial_torture_catalog


# Human-readable causal explanation templates for distilled hardware laws
LAW_DESCRIPTIONS: Dict[str, Tuple[str, str]] = {
    "D1_STREAM0_IMPLICIT_SYNC": (
        "Side stream MUST use cudaStreamNonBlocking (or redirect Main off legacy stream 0) "
        "to avoid CUDA Legacy Default Stream implicit global barrier deadlocks.",
        "CUDA_SPEC",
    ),
    "D2_HYPERQ_HOL_BLOCKING": (
        "Under CUDA_DEVICE_MAX_CONNECTIONS=1, sharing a single HW queue with a parked "
        "WaitValue or unconfirmed/re-entering side launch causes HoL deadlock; require "
        "startup ready_handshake or Green Context dedicated hardware engine queues.",
        "CUDA_SPEC+NEEDS_SILICON",
    ),
    "D3_DEVICE_SYNC_DEADLOCK": (
        "Any long-lived GPU side loop blocks cudaDeviceSynchronize()/cudaFree() unless "
        "paired with a sync_yield_hook (mapped stop_flag drain) or bounded idle_exit_us.",
        "CUDA_SPEC+NEEDS_SILICON",
    ),
    "D3_REARM_RACE_DEADLOCK": (
        "Eager re-arm after sync_yield_hook MUST wait for startup ready_handshake to "
        "prevent back-to-back empty_cache() races.",
        "CUDA_SPEC",
    ),
    "D4_SM_SATURATION_STARVATION": (
        "When Main saturates 100% of SMs with bidirectional HBM wait, non-resident or "
        "SM-releasing paradigms (P3/P4/P5) starve unless isolated via complementary Green Contexts.",
        "CUDA_SPEC",
    ),
    "D5_COOP_SM_COUNT_MISMATCH": (
        "Complementary Green Contexts MUST virtualize cudaGetDeviceProperties / "
        "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT) via sm_count_hook; otherwise full-SM "
        "cooperative launches fail with cudaErrorCooperativeLaunchTooLarge.",
        "CUDA_SPEC",
    ),
    "D5_COOP_SM_RESIDENCY_DEADLOCK": (
        "A 1-thread resident CTA on SM[0] prevents full-SM cooperative kernels from "
        "co-residing unless intercepted by coop_yield_hook or partitioned via Green Contexts.",
        "CUDA_SPEC",
    ),
    "D5_HANDWRITTEN_BARRIER_UNHOOKED": (
        "Ordinary full-SM software-barrier kernels bypass cudaLaunchCooperativeKernel hooks; "
        "only complementary Green Context + sm_count_hook (or bounded idle_exit_us) guarantees immunity.",
        "CUDA_SPEC",
    ),
    "D6_GRAPH_STATIC_SEQ_STALL": (
        "CUDA Graph replay repeats static captured parameters; HBM doorbell sequence IDs "
        "MUST be incremented dynamically on GPU via atomicAdd (kernel_1t_gpu_atomic_seq).",
        "CUDA_SPEC",
    ),
    "D6_GRAPH_DORMANT_NO_WAKEUP": (
        "During pure CUDA Graph replay, Host lazy re-arm code does not execute; an "
        "auto-exited side worker deadlocks replay unless kept resident or woken on GPU.",
        "CUDA_SPEC",
    ),
}


@dataclass
class MetaEpochSummary:
    epoch: int
    generation: int
    laws_distilled: int
    adversarial_injected: Optional[str] = None
    adversarial_impact: Dict[str, int] = field(default_factory=dict)
    policy_action: str = "update"
    hypervolume_before: float = 0.0
    hypervolume_after: float = 0.0
    operator_weights: Dict[str, float] = field(default_factory=dict)


class MetaEvolver:
    """Outer Meta-RSI controller upgrading invariants, adversarial tests, and operator policy."""

    def __init__(self, knowledge_path: Optional[Path] = None):
        self.knowledge_path = knowledge_path
        self.distilled_laws: List[Dict[str, Any]] = []
        self.adversarial_catalog = build_adversarial_torture_catalog()
        self.epoch_count: int = 0
        self.epoch_logs: List[MetaEpochSummary] = []

        # Operator credit tracking since last Meta epoch
        self._op_calls: Counter[str] = Counter()
        self._op_hv_gain: Dict[str, float] = {op: 0.0 for op in OPERATOR_NAMES}
        self._op_progress_gain: Dict[str, float] = {op: 0.0 for op in OPERATOR_NAMES}

        # Policy rollback state (tracked per evaluator test-suite epoch)
        self._best_policy_weights: Optional[Dict[str, float]] = None
        self._best_hv_in_suite_epoch: float = -1.0
        self._stagnant_epochs: int = 0
        self._last_suite_epoch: int = 0

    def record_inner_step(
        self, operator: str, delta_hv: float, improved_archive: bool
    ) -> None:
        if operator not in self._op_hv_gain:
            return
        self._op_calls[operator] += 1
        self._op_hv_gain[operator] += max(0.0, delta_hv)
        if improved_archive:
            self._op_progress_gain[operator] += 1.0

    def distill_hardware_laws(
        self, archive: ParetoMapElitesArchive
    ) -> List[Dict[str, Any]]:
        """Extract verified empirical deadlock laws from all failure traces in the archive."""
        cause_counts: Counter[str] = Counter()
        sample_cycles: Dict[str, List[str]] = {}
        sample_genomes: Dict[str, str] = {}

        for rec in archive.all_records():
            for tres in rec.torture_results:
                if not tres.passed and tres.root_cause_tag:
                    tag = tres.root_cause_tag
                    cause_counts[tag] += 1
                    if tag not in sample_cycles and tres.deadlock_cycle:
                        sample_cycles[tag] = tres.deadlock_cycle
                        sample_genomes[tag] = rec.genome_id

        laws: List[Dict[str, Any]] = []
        for tag, count in cause_counts.most_common():
            desc, provenance = LAW_DESCRIPTIONS.get(
                tag, (f"Observed recurring failure cause {tag}.", "EMPIRICAL")
            )
            laws.append(
                {
                    "root_cause_tag": tag,
                    "observed_failures": count,
                    "provenance": provenance,
                    "law": desc,
                    "evidence_genome_id": sample_genomes.get(tag, ""),
                    "sample_deadlock_cycle": sample_cycles.get(tag, []),
                }
            )

        self.distilled_laws = laws
        if self.knowledge_path is not None:
            self.knowledge_path.parent.mkdir(parents=True, exist_ok=True)
            self.knowledge_path.write_text(
                json.dumps({"single_gpu_deadlock_laws": laws}, indent=2),
                encoding="utf-8",
            )
        return laws

    def select_adversarial_case(
        self, archive: ParetoMapElitesArchive, evaluator: SingleGpuEvaluator
    ) -> Optional[str]:
        """Audit current Pareto champions to identify the sharpest untested vulnerability."""
        front = archive.pareto_front()
        if not front:
            return None

        active_ids = {c.case_id for c in evaluator.active_torture_suite()}

        # Priority 1: If any champion relies on coop_yield_hook (no Green Context), attack with hand-written barrier!
        if "T_ADV_handwritten_full_sm_barrier" not in active_ids:
            if any(
                r.genome.sm_partition_mode != "green_ctx_complementary"
                for r in front
            ):
                return "T_ADV_handwritten_full_sm_barrier"

        # Priority 2: If any champion uses sync_yield_hook, attack with back-to-back empty_cache storm!
        if "T_ADV_double_empty_cache" not in active_ids:
            if any(r.genome.sync_yield_hook for r in front):
                return "T_ADV_double_empty_cache"

        # Priority 3: Compound Stream0 + MAX_CONNECTIONS=1 + CUDA Graph + Sync stress!
        if "T_ADV_stream0_plus_max_conn_1_graph" not in active_ids:
            return "T_ADV_stream0_plus_max_conn_1_graph"

        # Priority 4: Small 8-SM stress GPU extreme contention!
        if "T_ADV_small_gpu_8sm_stress" not in active_ids:
            return "T_ADV_small_gpu_8sm_stress"

        return None

    def evolve_operator_policy(
        self, proposer: CausalEvolutionProposer, current_hv: float, suite_epoch: int
    ) -> str:
        """Update proposer operator probabilities by measured HV/progress gain with rollback."""
        # Reset rollback baseline whenever the test suite itself grew harder
        if suite_epoch != self._last_suite_epoch:
            self._last_suite_epoch = suite_epoch
            self._best_hv_in_suite_epoch = current_hv
            self._best_policy_weights = dict(proposer.operator_weights)
            self._stagnant_epochs = 0
            self._reset_counters()
            return "reset_for_new_adversarial_suite"

        action = "update"
        if current_hv > self._best_hv_in_suite_epoch + 1e-5:
            self._best_hv_in_suite_epoch = current_hv
            self._best_policy_weights = dict(proposer.operator_weights)
            self._stagnant_epochs = 0
        else:
            self._stagnant_epochs += 1

        if self._stagnant_epochs >= 2 and self._best_policy_weights is not None:
            # Roll back policy and boost exploratory escape slightly
            proposer.operator_weights = dict(self._best_policy_weights)
            proposer.operator_weights["exploratory_mutation"] = min(
                0.22, proposer.operator_weights.get("exploratory_mutation", 0.08) + 0.05
            )
            self._normalize_weights(proposer.operator_weights)
            self._stagnant_epochs = 0
            action = "rollback_and_boost_explore"
        else:
            # Multiplicative weight update proportional to HV gain + archive progress
            for op in OPERATOR_NAMES:
                calls = max(1, self._op_calls.get(op, 0))
                reward = (self._op_hv_gain[op] * 15.0 + self._op_progress_gain[op] * 0.4) / calls
                factor = 1.0 + min(0.8, reward)
                proposer.operator_weights[op] = max(
                    0.05, proposer.operator_weights.get(op, 0.1) * (0.85 + 0.30 * factor)
                )
            self._normalize_weights(proposer.operator_weights)

        self._reset_counters()
        return action

    @staticmethod
    def _normalize_weights(weights: Dict[str, float]) -> None:
        total = sum(weights.values())
        if total <= 0:
            return
        for k in list(weights.keys()):
            weights[k] = round(weights[k] / total, 4)

    def _reset_counters(self) -> None:
        self._op_calls.clear()
        for op in OPERATOR_NAMES:
            self._op_hv_gain[op] = 0.0
            self._op_progress_gain[op] = 0.0

    def run_meta_epoch(
        self,
        *,
        generation: int,
        archive: ParetoMapElitesArchive,
        evaluator: SingleGpuEvaluator,
        proposer: CausalEvolutionProposer,
        enable_adversarial: bool = True,
    ) -> MetaEpochSummary:
        """Execute one complete outer-loop Meta-RSI cycle."""
        self.epoch_count += 1
        hv_before = archive.hypervolume()

        # 1. Distill empirical deadlock laws into persistent knowledge base
        laws = self.distill_hardware_laws(archive)

        # 2. Evolve proposer operator policy (with automatic rollback on stagnation)
        policy_action = self.evolve_operator_policy(
            proposer, hv_before, evaluator.meta_epoch
        )

        # 3. Adversarial torture co-evolution (audit champions -> guardrail check -> re-evaluate)
        injected_id: Optional[str] = None
        impact: Dict[str, int] = {}
        if enable_adversarial:
            cand_case_id = self.select_adversarial_case(archive, evaluator)
            if cand_case_id is not None:
                spec = self.adversarial_catalog[cand_case_id]
                admitted, _msg = evaluator.add_adversarial_case(spec)
                if admitted:
                    injected_id = cand_case_id
                    impact = archive.reevaluate_all(evaluator)
                    # Re-distill immediately with newly exposed deadlock traces!
                    laws = self.distill_hardware_laws(archive)
                    self._last_suite_epoch = evaluator.meta_epoch
                    self._best_hv_in_suite_epoch = archive.hypervolume()

        hv_after = archive.hypervolume()
        summary = MetaEpochSummary(
            epoch=self.epoch_count,
            generation=generation,
            laws_distilled=len(laws),
            adversarial_injected=injected_id,
            adversarial_impact=impact,
            policy_action=policy_action,
            hypervolume_before=hv_before,
            hypervolume_after=hv_after,
            operator_weights=dict(proposer.operator_weights),
        )
        self.epoch_logs.append(summary)
        return summary

    def logs_as_dicts(self) -> List[Dict[str, Any]]:
        return [asdict(s) for s in self.epoch_logs]
