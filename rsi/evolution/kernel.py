"""Layer 2 (L2) Acyclic Evolution Control Kernel (inspired by CANNBot-RSI `src/rsi/evolution/`).

STRICT DEPENDENCY RULE:
  This module imports ONLY from `rsi.interface` (L1) and Python stdlib!
  Zero direct imports of concrete backends, evaluators, archives, or domains.
  All concrete implementations are resolved via `ComponentRegistry` injected by L4 Composition Root.
"""

from __future__ import annotations

from typing import Any, Dict, List

from rsi.interface import (
    BudgetGuardrail,
    CasPromotionRecord,
    ComponentRegistry,
    SuiteFreezeSnapshot,
)


class EvolutionKernel:
    """Domain-agnostic L2 control loop enforcing Suite Freeze, Dedup, Budget, Meta-RSI, and CAS."""

    def __init__(self, registry: ComponentRegistry, budget: BudgetGuardrail) -> None:
        self.registry = registry
        self.budget = budget

    def run_evolution(
        self,
        *,
        seed_genomes: List[Any],
        gpu_profile_name: str,
        enable_adversarial: bool = True,
    ) -> Dict[str, Any]:
        evaluator = self.registry.get("evaluator")
        archive = self.registry.get("archive")
        proposer = self.registry.get("proposer")
        meta = self.registry.get("meta_evolver")
        dedup = self.registry.get("dedup")
        lineage = self.registry.get("lineage_store")
        refinery = self.registry.get("refinery")
        cas_store = self.registry.get("cas_store")

        eval_count = 0
        seed_summaries: List[Dict[str, Any]] = []

        # Epoch 0 Suite Freeze (CANNBot-RSI / RQGM invariant)
        suite_freeze: SuiteFreezeSnapshot = evaluator.freeze_suite()

        # Cross-session warm-start: load any prior verified exemplars from SQLite lineage DB
        warmstart_rows = lineage.query_top_warmstart_exemplars(gpu_profile_name, limit=3)

        # -------------------- Phase 0: Seed Evaluation Distributed Across Islands --------------------
        for idx, genome in enumerate(seed_genomes):
            fp = dedup.compute_fingerprint(genome)
            dedup.register(fp, genome.genome_id())
            rec = evaluator.evaluate(genome)
            eval_count += 1

            island_id = idx % len(archive.islands)
            archive.add_to_island(rec, island_id)
            lineage.record_node(rec, island_id, fp)
            refinery.ingest_evaluation(rec)

            seed_summaries.append(
                {
                    "name": genome.name,
                    "genome_id": rec.genome_id,
                    "canonical_passed": f"{rec.canonical_passed}/{rec.canonical_total}",
                    "failed_root_causes": rec.failed_root_causes,
                    "passed_hard_gates": rec.passed_hard_gates,
                }
            )

        meta.synthesize_meta_scratchpad(archive, refinery)
        archive.history.append(
            {
                "generation": 0,
                "suite_hash": suite_freeze.suite_hash,
                "evaluated": len(archive.records),
                "valid": len(archive.valid_records()),
                "pareto_size": len(archive.pareto_front()),
                "hypervolume": archive.hypervolume(),
                "active_torture_cases": len(evaluator.active_case_ids()),
                "dedup_rejected": dedup.stats()["duplicates_rejected"],
            }
        )

        # -------------------- Main Dual-Loop RSI Generations --------------------
        for gen in range(1, self.budget.max_generations + 1):
            if eval_count >= self.budget.max_total_evaluations:
                break

            # AdaEvolve L3 check: if all islands stagnant, trigger System-2 Meta-Guidance
            system2_active = archive.check_global_stagnation()

            for _ in range(self.budget.batch_size):
                if eval_count >= self.budget.max_total_evaluations:
                    break

                # AdaEvolve L2: Cross-island globally-normalized UCB routing
                island_id = archive.select_island_ucb()
                explore_intensity = archive.island_exploration_intensity(island_id)

                # ShinkaEvolve: Stepping-stone weighted parent + diverse cross-island inspirations
                parent, inspirations = archive.sample_parent_and_inspirations(island_id)

                # KernelEvolve: Two-stage conditional retrieval + SQL sibling failure lookup
                bottlenecks = parent.perf.bottleneck_tags if parent.perf else []
                conditional_cards = refinery.retrieve_conditional_cards(
                    parent.failed_root_causes, bottlenecks
                )
                sibling_failures = lineage.query_sibling_failures(parent.genome_id, limit=4)

                # Pre-evaluation Canonical Fingerprint Novelty Rejection (KernelAgent + ShinkaEvolve)
                cand = None
                fp = ""
                for attempt in range(self.budget.max_dedup_retries):
                    proposal = proposer.propose_from_context(
                        parent=parent,
                        inspirations=inspirations,
                        conditional_cards=conditional_cards,
                        sibling_failures=sibling_failures,
                        scratchpad=meta.latest_scratchpad,
                        explore_intensity=min(0.95, explore_intensity + 0.05 * attempt),
                        system2_trigger=(system2_active and attempt == 0),
                        generation=gen,
                    )
                    proposal_fp = dedup.compute_fingerprint(proposal)
                    if not dedup.is_duplicate(proposal_fp):
                        cand = proposal
                        fp = proposal_fp
                        break

                if cand is None:
                    # Fallback accept last novel structural variant if space locally saturated
                    continue

                dedup.register(fp, cand.genome_id())
                rec = evaluator.evaluate(cand)
                eval_count += 1

                _improved, delta_hv = archive.add_to_island(
                    rec, island_id, parent_id=parent.genome_id
                )
                lineage.record_node(rec, island_id, fp)
                lineage.record_trajectory(
                    child_record=rec, parent_record=parent, delta_hv=delta_hv
                )
                refinery.ingest_evaluation(rec)
                meta.record_eval()

            # Periodic cross-island ring migration
            if (
                archive.strategy.migration_interval > 0
                and gen % archive.strategy.migration_interval == 0
            ):
                archive.migrate_ring()

            archive.history.append(
                {
                    "generation": gen,
                    "suite_hash": suite_freeze.suite_hash,
                    "evaluated": len(archive.records),
                    "valid": len(archive.valid_records()),
                    "pareto_size": len(archive.pareto_front()),
                    "hypervolume": archive.hypervolume(),
                    "active_torture_cases": len(evaluator.active_case_ids()),
                    "dedup_rejected": dedup.stats()["duplicates_rejected"],
                }
            )

            # -------------------- Outer Meta-RSI Epoch --------------------
            if self.budget.meta_interval > 0 and gen % self.budget.meta_interval == 0:
                dstats = dedup.stats()
                rej_rate = dstats["duplicates_rejected"] / max(1, dstats["total_checked"])
                meta.run_meta_epoch(
                    generation=gen,
                    archive=archive,
                    evaluator=evaluator,
                    proposer=proposer,
                    refinery=refinery,
                    dedup_reject_rate=rej_rate,
                    enable_adversarial=enable_adversarial,
                )
                # Freeze updated suite snapshot for the next epoch
                suite_freeze = evaluator.freeze_suite()

        # -------------------- Final Blind OOD Gate + CAS Atomic Promotion --------------------
        final_suite = evaluator.freeze_suite()
        ood_results: Dict[str, Dict[str, Any]] = {}
        promotions: List[CasPromotionRecord] = []
        for rec in archive.pareto_front():
            ood_rep = evaluator.evaluate_blind_ood(rec.genome)
            ood_results[rec.genome_id] = ood_rep
            promo = cas_store.promote(rec.genome, rec, final_suite, ood_rep)
            if promo is not None:
                promotions.append(promo)

        return {
            "eval_count": eval_count,
            "warmstart_exemplars_loaded": len(warmstart_rows),
            "seed_summaries": seed_summaries,
            "final_suite": {
                "suite_epoch": final_suite.suite_epoch,
                "suite_hash": final_suite.suite_hash,
                "case_ids": list(final_suite.case_ids),
            },
            "dedup_stats": dedup.stats(),
            "refinery_state": refinery.export_state(),
            "ood_results": ood_results,
            "cas_promotions": [p.to_dict() for p in promotions],
            "population_descriptor": archive.population_descriptor(),
            "latest_scratchpad": meta.latest_scratchpad.to_dict()
            if meta.latest_scratchpad
            else None,
        }
