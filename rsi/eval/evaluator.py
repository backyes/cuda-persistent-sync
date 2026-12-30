"""Immutable Tier 0 -> Tier 1 -> Tier 2 evaluator producing multi-objective fitness & diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import hashlib
import json

from rsi.backends.base import (
    ExecutionBackend,
    PerfReport,
    StaticAuditReport,
    TortureCaseResult,
    TortureCaseSpec,
)
from rsi.core.genome import ConcurrencyGenome
from rsi.eval.static_audit import run_static_audit
from rsi.eval.torture_suite import build_blind_ood_suite, build_canonical_torture_suite
from rsi.interface import EvaluatorProtocol, SuiteFreezeSnapshot


@dataclass
class EvaluationRecord:
    """Complete immutable evaluation outcome for one candidate ConcurrencyGenome."""

    genome: ConcurrencyGenome
    genome_id: str
    backend_name: str
    gpu_profile_name: str
    static_audit: StaticAuditReport
    torture_results: List[TortureCaseResult]
    perf: Optional[PerfReport]

    # Aggregated gates & 3D Pareto objective vector (all in [0, 1], maximize)
    canonical_passed: int
    canonical_total: int
    adversarial_passed: int
    adversarial_total: int
    all_torture_passed: bool
    passed_hard_gates: bool
    objectives: Tuple[float, float, float]  # (f_lat, f_main, f_res)
    progress_score: float  # continuous ranking signal for parent selection among failed candidates
    failed_root_causes: List[str] = field(default_factory=list)
    meta_epoch_evaluated: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "genome_id": self.genome_id,
            "backend_name": self.backend_name,
            "gpu_profile_name": self.gpu_profile_name,
            "static_audit": self.static_audit.to_dict(),
            "torture_results": [r.to_dict() for r in self.torture_results],
            "perf": self.perf.to_dict() if self.perf else None,
            "canonical_passed": self.canonical_passed,
            "canonical_total": self.canonical_total,
            "adversarial_passed": self.adversarial_passed,
            "adversarial_total": self.adversarial_total,
            "all_torture_passed": self.all_torture_passed,
            "passed_hard_gates": self.passed_hard_gates,
            "objectives": list(self.objectives),
            "progress_score": self.progress_score,
            "failed_root_causes": self.failed_root_causes,
            "meta_epoch_evaluated": self.meta_epoch_evaluated,
        }


def compute_objectives(
    perf: PerfReport, intrusiveness: float
) -> Tuple[float, float, float]:
    """Map microsecond performance metrics to 3D normalized Pareto objectives in [0, 1].

    Axis 0 (f_lat):  Microsecond scheduling responsiveness (P99 react latency)
    Axis 1 (f_main): Primary model protection (P99 slowdown protection)
    Axis 2 (f_res):  Resource minimality (SM footprint + low intrusiveness + low host launches)
    """
    f_lat = 1.0 / (1.0 + (perf.react_p99_us / 10.0))
    f_main = max(0.0, 1.0 - (perf.main_slowdown_p99_pct / 15.0))
    f_res = max(
        0.0,
        1.0
        - (perf.sm_footprint_pct / 15.0)
        - (0.35 * intrusiveness)
        - (2.0 * min(0.25, perf.host_launch_ratio)),
    )
    return (round(f_lat, 5), round(f_main, 5), round(f_res, 5))


class SingleGpuEvaluator(EvaluatorProtocol):
    """Immutable evaluator enforcing Tier 0 audit, Tier 1 D1-D6+Adversarial torture, Tier 2 perf, and Blind OOD."""

    def __init__(
        self,
        backend: ExecutionBackend,
        *,
        host_launch_ratio_cap: float = 0.05,
        eval_seed: int = 42,
    ):
        self.backend = backend
        self.host_launch_ratio_cap = host_launch_ratio_cap
        self.eval_seed = eval_seed
        self.canonical_suite: List[TortureCaseSpec] = build_canonical_torture_suite()
        self.adversarial_suite: List[TortureCaseSpec] = []
        self.blind_ood_suite: List[TortureCaseSpec] = build_blind_ood_suite()
        self.meta_epoch: int = 0

    def active_torture_suite(self) -> List[TortureCaseSpec]:
        return list(self.canonical_suite) + list(self.adversarial_suite)

    def active_case_ids(self) -> List[str]:
        return [c.case_id for c in self.active_torture_suite()]

    def freeze_suite(self) -> SuiteFreezeSnapshot:
        """RQGM / CANNBot-RSI Suite Freeze: return immutable snapshot hash of active cases."""
        cids = tuple(self.active_case_ids())
        raw = json.dumps({"epoch": self.meta_epoch, "cases": list(cids)}, sort_keys=True)
        shash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return SuiteFreezeSnapshot(
            suite_epoch=self.meta_epoch,
            case_ids=cids,
            suite_hash=shash,
        )

    def evaluate_blind_ood(self, genome: ConcurrencyGenome) -> Dict[str, Any]:
        """Run Held-Out Blind OOD validation suite (never exposed to inner-loop search)."""
        results = [self.backend.run_torture_case(genome, c) for c in self.blind_ood_suite]
        passed_cnt = sum(1 for r in results if r.passed)
        failed = [
            {"case_id": r.case_id, "cause": r.root_cause_tag, "details": r.details}
            for r in results
            if not r.passed
        ]
        return {
            "passed": passed_cnt == len(results),
            "passed_count": passed_cnt,
            "total": len(results),
            "failed_cases": failed,
        }

    def add_adversarial_case(self, case: TortureCaseSpec) -> Tuple[bool, str]:
        """Guardrail-checked injection of a Meta-RSI adversarial test case.

        A proposed adversarial test is only admitted if the pure main-model baseline
        passes it cleanly (prevents broken/impossible tests from corrupting evaluation).
        """
        existing_ids = {c.case_id for c in self.active_torture_suite()}
        if case.case_id in existing_ids:
            return False, f"Case {case.case_id} already active."

        baseline = self.backend.run_pure_main_baseline(case)
        if not baseline.passed:
            return (
                False,
                f"Rejected {case.case_id}: failed pure main-model baseline ({baseline.details}).",
            )
        self.adversarial_suite.append(case)
        self.meta_epoch += 1
        return True, f"Admitted adversarial torture case {case.case_id}."

    def evaluate(self, genome: ConcurrencyGenome) -> EvaluationRecord:
        gid = genome.genome_id()
        audit = run_static_audit(genome, self.backend.gpu_profile)

        if not audit.passed:
            return EvaluationRecord(
                genome=genome,
                genome_id=gid,
                backend_name=self.backend.backend_name,
                gpu_profile_name=self.backend.gpu_profile.name,
                static_audit=audit,
                torture_results=[],
                perf=None,
                canonical_passed=0,
                canonical_total=len(self.canonical_suite),
                adversarial_passed=0,
                adversarial_total=len(self.adversarial_suite),
                all_torture_passed=False,
                passed_hard_gates=False,
                objectives=(0.0, 0.0, 0.0),
                progress_score=0.0,
                failed_root_causes=["TIER0_STATIC_VIOLATION"],
                meta_epoch_evaluated=self.meta_epoch,
            )

        # Tier 1: Run all canonical D1-D6 + admitted adversarial cases
        torture_results: List[TortureCaseResult] = []
        failed_causes: List[str] = []
        canon_pass = 0
        adv_pass = 0

        for case in self.active_torture_suite():
            res = self.backend.run_torture_case(genome, case)
            torture_results.append(res)
            if res.passed:
                if case.origin == "canonical":
                    canon_pass += 1
                else:
                    adv_pass += 1
            else:
                if res.root_cause_tag and res.root_cause_tag not in failed_causes:
                    failed_causes.append(res.root_cause_tag)

        total_cases = len(self.canonical_suite) + len(self.adversarial_suite)
        total_passed = canon_pass + adv_pass
        all_torture_passed = total_passed == total_cases

        # Run Tier 2 perf benchmark whenever canonical D1-D6 passes (or at least >= 5/6 for diagnostics)
        perf: Optional[PerfReport] = None
        if canon_pass >= max(1, len(self.canonical_suite) - 1):
            perf = self.backend.run_perf_benchmark(genome, seed=self.eval_seed)

        passed_hard_gates = (
            all_torture_passed
            and perf is not None
            and perf.passed_sla
            and perf.host_launch_ratio <= self.host_launch_ratio_cap
        )

        if passed_hard_gates and perf is not None:
            objectives = compute_objectives(perf, audit.intrusiveness_score)
            progress_score = round(10.0 + sum(objectives), 5)
        else:
            objectives = (0.0, 0.0, 0.0)
            pass_frac = total_passed / max(1, total_cases)
            perf_bonus = 0.0
            if perf is not None:
                o = compute_objectives(perf, audit.intrusiveness_score)
                perf_bonus = 0.25 * sum(o)
                if perf.host_launch_ratio > self.host_launch_ratio_cap:
                    failed_causes.append("HIGH_HOST_LAUNCH_RATIO")
            progress_score = round(pass_frac * 6.0 + perf_bonus, 5)

        return EvaluationRecord(
            genome=genome,
            genome_id=gid,
            backend_name=self.backend.backend_name,
            gpu_profile_name=self.backend.gpu_profile.name,
            static_audit=audit,
            torture_results=torture_results,
            perf=perf,
            canonical_passed=canon_pass,
            canonical_total=len(self.canonical_suite),
            adversarial_passed=adv_pass,
            adversarial_total=len(self.adversarial_suite),
            all_torture_passed=all_torture_passed,
            passed_hard_gates=passed_hard_gates,
            objectives=objectives,
            progress_score=progress_score,
            failed_root_causes=failed_causes,
            meta_epoch_evaluated=self.meta_epoch,
        )
