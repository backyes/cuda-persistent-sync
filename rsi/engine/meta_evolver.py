"""Outer-loop Meta-RSI v2: EvoX Strategy Meta-Evolution + ShinkaEvolve Meta-Scratchpad + RQGM Red Team.

Upgrades from RSI Academic Survey:
- UC Berkeley EvoX (arXiv:2602.23413, Ch. 6.2):
  * Evaluates SearchStrategySpec via difficulty-weighted progress
    J(S_t | D_t) = ((s_end - s_start) * log(1 + s_start)) / sqrt(W)
    to reward hard deep-plateau breakthroughs over early low-hanging gains.
  * Evolves & hot-swaps SearchStrategySpec conditioned on population descriptors, with rollback.
- Sakana AI ShinkaEvolve (ICLR 2026, Ch. 6.1):
  * Synthesizes 3-layer Online Meta-Scratchpad (Individual Summaries -> Global Insights
    -> Actionable Implementation Recommendations) to diffuse winning patterns across islands.
- Red Queen Gödel Machine (RQGM, Ch. 11 Case 6):
  * Drives parametric RedTeamAdversarialGenerator against Blue Pareto champions with
    epoch-level Suite Freeze and pure-main baseline guardrails.
- Huawei CANNBot-RSI (Ch. 8.3):
  * Delegates hardware law promotion to DualWitnessKnowledgeRefinery (no self-certification).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
import random
from typing import Any, Dict, List, Optional

from rsi.components.islands import MultiIslandAdaEvolveArchive
from rsi.engine.proposer import CausalEvolutionProposer
from rsi.eval.evaluator import SingleGpuEvaluator
from rsi.eval.torture_suite import RedTeamAdversarialGenerator
from rsi.interface import (
    KnowledgeRefineryProtocol,
    MetaScratchpad,
    SearchStrategySpec,
)


def compute_evox_difficulty_score(
    hv_start: float, hv_end: float, window_evals: int
) -> float:
    """EvoX difficulty-weighted strategy reward J(S_t | D_t) = (ds * log(1 + s_start)) / sqrt(W)."""
    ds = hv_end - hv_start
    w = max(1, window_evals)
    # Use log(1 + 5*s_start) + 0.1 so initial bootstrap (s_start=0) still gets non-zero gradient,
    # while high-score deep plateaus receive strong difficulty amplification!
    difficulty_weight = math.log(1.0 + 5.0 * max(0.0, hv_start)) + 0.15
    return round((ds * difficulty_weight) / math.sqrt(float(w)), 6)


@dataclass
class MetaEpochSummary:
    epoch: int
    generation: int
    established_laws: int
    revoked_laws: int
    strategy_id: str
    evox_j_score: float
    policy_action: str
    adversarial_injected: Optional[str] = None
    adversarial_impact: Dict[str, int] = field(default_factory=dict)
    hypervolume_before: float = 0.0
    hypervolume_after: float = 0.0
    scratchpad_insights: int = 0
    population_snapshot: Dict[str, Any] = field(default_factory=dict)


class MetaEvolver:
    """v2 Outer Meta-RSI controller integrating EvoX, ShinkaEvolve Meta-Scratchpad, and RQGM."""

    def __init__(self, *, seed: int = 314) -> None:
        self.rng = random.Random(seed)
        self.red_team = RedTeamAdversarialGenerator(seed=seed + 77)
        self.epoch_count: int = 0
        self.epoch_logs: List[MetaEpochSummary] = []
        self.latest_scratchpad: Optional[MetaScratchpad] = None

        # EvoX strategy evolution & rollback state
        self.active_strategy: SearchStrategySpec = SearchStrategySpec()
        self._best_strategy: SearchStrategySpec = self.active_strategy
        self._best_j_score: float = -1e9
        self._epoch_hv_start: float = 0.0
        self._epoch_evals: int = 0
        self._last_suite_epoch: int = 0
        self._stagnant_meta_epochs: int = 0
        self._strategy_version: int = 0

    def record_eval(self) -> None:
        self._epoch_evals += 1

    def synthesize_meta_scratchpad(
        self,
        archive: MultiIslandAdaEvolveArchive,
        refinery: KnowledgeRefineryProtocol,
    ) -> MetaScratchpad:
        """Build ShinkaEvolve 3-layer Online Meta-Scratchpad for cross-island knowledge diffusion."""
        front = archive.pareto_front()
        established = refinery.established_laws()

        # Layer 1: Individual Program Summaries (top Pareto champions)
        ind_summaries: List[str] = []
        for rec in front[:4]:
            g = rec.genome
            p = rec.perf
            lat = f"{p.react_p99_us:.2f}us" if p else "n/a"
            slow = f"{p.main_slowdown_p99_pct:.2f}%" if p else "n/a"
            ind_summaries.append(
                f"{rec.genome_id} ({g.paradigm}, thr={g.side_threads}, sm_part={g.sm_partition_mode}, "
                f"wait={g.hbm_wait_mode}, backoff={g.poll_backoff_ns}ns) -> reactP99={lat}, slowP99={slow}"
            )

        # Layer 2: Global Insights across islands
        desc = archive.population_descriptor()
        global_insights: List[str] = [
            f"Valid paradigm mix across {desc['num_islands']} islands: {desc['valid_paradigm_distribution']}",
            f"Dual-witness established deadlock laws: {len(established)} (revoked={refinery.summary_stats()['revoked']}).",
        ]
        if front:
            common_sig = {r.genome.hbm_signal_mode for r in front}
            common_wait = {r.genome.hbm_wait_mode for r in front}
            global_insights.append(
                f"Pareto convergence: signal_modes={sorted(common_sig)}, wait_modes={sorted(common_wait)}."
            )

        # Layer 3: Actionable Implementation Recommendations
        recs: List[str] = [law["recommended_action"] for law in established[:4]]
        if desc["system2_triggers"] > 0:
            recs.append(
                "Global plateau detected; prioritize cross-paradigm hybrids (P4/P5 + GreenCtx) and hook pruning."
            )

        pad = MetaScratchpad(
            epoch=self.epoch_count,
            individual_summaries=tuple(ind_summaries),
            global_insights=tuple(global_insights),
            implementation_recommendations=tuple(recs),
        )
        self.latest_scratchpad = pad
        return pad

    def evolve_search_strategy(
        self,
        *,
        archive: MultiIslandAdaEvolveArchive,
        proposer: CausalEvolutionProposer,
        current_hv: float,
        suite_epoch: int,
        dedup_reject_rate: float,
    ) -> tuple[str, float]:
        """EvoX-style SearchStrategySpec meta-evolution with difficulty-weighted J(S|D) & rollback."""
        j_score = compute_evox_difficulty_score(
            self._epoch_hv_start, current_hv, max(1, self._epoch_evals)
        )

        # Reset baseline when RQGM suite changed
        if suite_epoch != self._last_suite_epoch:
            self._last_suite_epoch = suite_epoch
            self._best_strategy = self.active_strategy
            self._best_j_score = j_score
            self._stagnant_meta_epochs = 0
            return "reset_baseline_new_suite", j_score

        if j_score > self._best_j_score:
            self._best_j_score = j_score
            self._best_strategy = self.active_strategy

        if current_hv <= self._epoch_hv_start + 1e-5:
            self._stagnant_meta_epochs += 1
        else:
            self._stagnant_meta_epochs = 0

        cur = self.active_strategy
        self._strategy_version += 1

        if self._stagnant_meta_epochs >= 2:
            # Roll back to best strategy and perturb toward stronger cross-island exploration
            nxt = replace(
                self._best_strategy,
                strategy_id=f"strat_v{self._strategy_version}_rollback_explore",
                explore_max=min(0.90, round(self._best_strategy.explore_max + 0.08, 2)),
                pivot_prob=min(0.28, round(self._best_strategy.pivot_prob + 0.06, 2)),
                scarcity_beta=min(1.40, round(self._best_strategy.scarcity_beta + 0.15, 2)),
            )
            action = "evox_rollback_and_diversify"
            self._stagnant_meta_epochs = 0
        elif dedup_reject_rate > 0.35:
            # High PTX/IR duplicate rejection -> broaden exploration & crossover
            nxt = replace(
                cur,
                strategy_id=f"strat_v{self._strategy_version}_anti_dup",
                explore_max=min(0.88, round(cur.explore_max + 0.06, 2)),
                crossover_prob=min(0.38, round(cur.crossover_prob + 0.05, 2)),
                universal_op_prob=max(0.30, round(cur.universal_op_prob - 0.04, 2)),
            )
            action = "evox_expand_diversity_on_high_dedup"
        elif current_hv > 0.40:
            # Deep high-score plateau -> concentrate on universal fine-tuning + hook pruning
            nxt = replace(
                cur,
                strategy_id=f"strat_v{self._strategy_version}_deep_refine",
                explore_min=max(0.08, round(cur.explore_min - 0.02, 2)),
                universal_op_prob=min(0.58, round(cur.universal_op_prob + 0.05, 2)),
                prune_prob=min(0.28, round(cur.prune_prob + 0.04, 2)),
                fitness_rank_alpha=min(1.50, round(cur.fitness_rank_alpha + 0.10, 2)),
            )
            action = "evox_deep_plateau_concentrate"
        else:
            nxt = replace(
                cur,
                strategy_id=f"strat_v{self._strategy_version}_adaptive",
                ucb_c=round(max(0.8, min(1.8, cur.ucb_c + self.rng.choice([-0.1, 0.1]))), 2),
                ada_rho=round(max(0.5, min(0.85, cur.ada_rho + self.rng.choice([-0.05, 0.05]))), 2),
            )
            action = "evox_adaptive_step"

        self.active_strategy = nxt
        archive.apply_strategy(nxt)
        proposer.apply_strategy(nxt)
        return action, j_score

    def run_meta_epoch(
        self,
        *,
        generation: int,
        archive: MultiIslandAdaEvolveArchive,
        evaluator: SingleGpuEvaluator,
        proposer: CausalEvolutionProposer,
        refinery: KnowledgeRefineryProtocol,
        dedup_reject_rate: float = 0.0,
        enable_adversarial: bool = True,
    ) -> MetaEpochSummary:
        """Execute one complete Outer Meta-RSI cycle (Refinery -> Scratchpad -> EvoX -> RQGM)."""
        self.epoch_count += 1
        hv_before = archive.hypervolume()

        # 1. Synthesize 3-layer Online Meta-Scratchpad from archive + dual-witness refinery
        pad = self.synthesize_meta_scratchpad(archive, refinery)

        # 2. EvoX SearchStrategySpec meta-evolution with J(S|D) & rollback
        policy_action, j_score = self.evolve_search_strategy(
            archive=archive,
            proposer=proposer,
            current_hv=hv_before,
            suite_epoch=evaluator.meta_epoch,
            dedup_reject_rate=dedup_reject_rate,
        )

        # 3. RQGM Parametric Red-Team Co-Evolution (epoch boundary)
        injected_id: Optional[str] = None
        impact: Dict[str, int] = {}
        if enable_adversarial:
            front = archive.pareto_front()
            active_ids = set(evaluator.active_case_ids())
            red_spec, _pred_exposed = self.red_team.select_sharpest_attack(
                evaluator.backend, front, active_ids
            )
            if red_spec is not None:
                admitted, _msg = evaluator.add_adversarial_case(red_spec)
                if admitted:
                    injected_id = red_spec.case_id
                    impact = archive.reevaluate_all(evaluator)
                    # Re-ingest freshly exposed deadlocks into Dual-Witness Refinery
                    for rec in archive.all_records():
                        if not rec.all_torture_passed:
                            refinery.ingest_evaluation(rec)
                    pad = self.synthesize_meta_scratchpad(archive, refinery)
                    self._last_suite_epoch = evaluator.meta_epoch

        hv_after = archive.hypervolume()
        self._epoch_hv_start = hv_after
        self._epoch_evals = 0

        rstats = refinery.summary_stats()
        summary = MetaEpochSummary(
            epoch=self.epoch_count,
            generation=generation,
            established_laws=rstats["established"],
            revoked_laws=rstats["revoked"],
            strategy_id=self.active_strategy.strategy_id,
            evox_j_score=j_score,
            policy_action=policy_action,
            adversarial_injected=injected_id,
            adversarial_impact=impact,
            hypervolume_before=hv_before,
            hypervolume_after=hv_after,
            scratchpad_insights=len(pad.global_insights),
            population_snapshot=archive.population_descriptor(),
        )
        self.epoch_logs.append(summary)
        return summary

    def logs_as_dicts(self) -> List[Dict[str, Any]]:
        return [asdict(s) for s in self.epoch_logs]
