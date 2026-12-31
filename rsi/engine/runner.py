"""Composition Root (L4) wiring all L1/L2/L3 components into ComponentRegistry and running v2 RSI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from rsi.backends.base import ExecutionBackend
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle, render_cuda_source
from rsi.components.cas_store import ContentAddressedPromotionStore
from rsi.components.dedup import CanonicalFingerprintDeduplicator
from rsi.components.islands import MultiIslandAdaEvolveArchive
from rsi.components.lineage_store import SqliteLineageStore
from rsi.components.refinery import DualWitnessKnowledgeRefinery
from rsi.core.genome import build_seed_genomes
from rsi.engine.meta_evolver import MetaEvolver
from rsi.engine.proposer import CausalEvolutionProposer, LLMProposerAdapter
from rsi.eval.evaluator import SingleGpuEvaluator
from rsi.evolution.kernel import EvolutionKernel
from rsi.interface import BudgetGuardrail, ComponentRegistry, SearchStrategySpec


@dataclass
class RsiConfig:
    generations: int = 40
    batch_size: int = 5
    meta_interval: int = 8
    enable_adversarial: bool = True
    num_islands: int = 4
    seed: int = 42
    output_dir: str = "outputs/rsi_run"
    shared_lineage_db: Optional[str] = None  # Optional cross-session SQLite DB for warm-start


class RsiRunner:
    """L4 Composition Root assembling ComponentRegistry and invoking L2 EvolutionKernel."""

    def __init__(
        self,
        backend: ExecutionBackend,
        config: RsiConfig,
        *,
        llm_adapter: Optional[LLMProposerAdapter] = None,
    ) -> None:
        self.backend = backend
        self.config = config
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        strategy = SearchStrategySpec(num_islands=config.num_islands)
        self.evaluator = SingleGpuEvaluator(backend, eval_seed=config.seed)
        self.archive = MultiIslandAdaEvolveArchive(strategy=strategy, seed=config.seed)
        self.proposer = CausalEvolutionProposer(
            min_green_ctx_sms=backend.gpu_profile.green_ctx_min_sms,
            seed=config.seed + 7,
            llm_adapter=llm_adapter,
        )
        self.proposer.apply_strategy(strategy)
        self.meta = MetaEvolver(seed=config.seed + 31)
        self.dedup = CanonicalFingerprintDeduplicator(source_renderer=render_cuda_source)

        db_path = (
            Path(config.shared_lineage_db)
            if config.shared_lineage_db
            else self.out_dir / "lineage.sqlite"
        )
        self.lineage = SqliteLineageStore(db_path)
        self.refinery = DualWitnessKnowledgeRefinery(self.out_dir / "refinery")
        self.cas_store = ContentAddressedPromotionStore(
            self.out_dir / "cas", bundle_emitter=emit_cuda_extension_bundle
        )

        # Register all components in L1 ComponentRegistry (strict dependency inversion!)
        self.registry = ComponentRegistry()
        self.registry.register("evaluator", self.evaluator)
        self.registry.register("archive", self.archive)
        self.registry.register("proposer", self.proposer)
        self.registry.register("meta_evolver", self.meta)
        self.registry.register("dedup", self.dedup)
        self.registry.register("lineage_store", self.lineage)
        self.registry.register("refinery", self.refinery)
        self.registry.register("cas_store", self.cas_store)

        self.budget = BudgetGuardrail(
            max_generations=config.generations,
            batch_size=config.batch_size,
            max_total_evaluations=config.generations * config.batch_size + 20,
            meta_interval=config.meta_interval,
        )
        self.kernel = EvolutionKernel(self.registry, self.budget)

    def run(self) -> Dict[str, Any]:
        seeds = build_seed_genomes(
            min_green_ctx_sms=self.backend.gpu_profile.green_ctx_min_sms
        )
        kernel_out = self.kernel.run_evolution(
            seed_genomes=seeds,
            gpu_profile_name=self.backend.gpu_profile.name,
            enable_adversarial=self.config.enable_adversarial,
        )

        # Persist archive, RLVR trajectory JSONL, and Markdown report
        self.archive.save_json(self.out_dir / "archive.json")
        rlvr_count = self.lineage.export_rlvr_trajectories(
            self.out_dir / "trajectories_rlvr.jsonl"
        )
        self.lineage.close()

        report_md = self._build_markdown_report(kernel_out, rlvr_count)
        report_path = self.out_dir / "rsi_report.md"
        report_path.write_text(report_md, encoding="utf-8")

        summary = {
            "architecture_version": "v2_survey_aligned",
            "config": asdict(self.config),
            "backend": self.backend.backend_name,
            "gpu_profile": self.backend.gpu_profile.name,
            "total_evaluated": len(self.archive.records),
            "valid_solutions": len(self.archive.valid_records()),
            "pareto_count": len(self.archive.pareto_front()),
            "final_hypervolume": self.archive.hypervolume(),
            "active_torture_cases": kernel_out["final_suite"]["case_ids"],
            "suite_hash": kernel_out["final_suite"]["suite_hash"],
            "dedup_stats": kernel_out["dedup_stats"],
            "refinery_stats": kernel_out["refinery_state"]["stats"],
            "laws_distilled": kernel_out["refinery_state"]["stats"]["established"],
            "cas_promoted_count": len(kernel_out["cas_promotions"]),
            "cas_promotions": kernel_out["cas_promotions"],
            "ood_results": kernel_out["ood_results"],
            "rlvr_trajectories_exported": rlvr_count,
            "population_descriptor": kernel_out["population_descriptor"],
            "meta_epochs": self.meta.logs_as_dicts(),
            "seed_summaries": kernel_out["seed_summaries"],
            "emitted_bundles": [p["artifact_paths"] for p in kernel_out["cas_promotions"]],
            "report_path": str(report_path),
        }
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    def _build_markdown_report(
        self, kernel_out: Dict[str, Any], rlvr_count: int
    ) -> str:
        lines: List[str] = []
        prof = self.backend.gpu_profile
        front = self.archive.pareto_front()
        dedup = kernel_out["dedup_stats"]
        rstate = kernel_out["refinery_state"]
        rstats = rstate["stats"]
        pdesc = kernel_out["population_descriptor"]
        ood = kernel_out["ood_results"]
        promos = kernel_out["cas_promotions"]

        lines.append(f"# Single-GPU Concurrency RSI v2 Report ({prof.name} / {self.backend.backend_name})")
        lines.append("")
        lines.append("## 1. Run Summary (Survey-Aligned v2 Architecture)")
        lines.append(
            f"- **Backend**: `{self.backend.backend_name}` | **GPU Profile**: `{prof.name}` "
            f"({prof.total_sms} SMs, min GreenCtx={prof.green_ctx_min_sms} SMs)"
        )
        lines.append(
            f"- **AdaEvolve Multi-Island**: {pdesc['num_islands']} islands "
            f"(dynamic spawned={pdesc['dynamic_islands_spawned']}, ring migrations={pdesc['migrations_performed']}, "
            f"L3 System-2 triggers={pdesc['system2_triggers']})"
        )
        lines.append(
            f"- **Pre-Eval Canonical Dedup (KernelAgent/ShinkaEvolve)**: "
            f"checked={dedup['total_checked']}, rejected_pseudo_duplicates={dedup['duplicates_rejected']} "
            f"({(dedup['duplicates_rejected'] / max(1, dedup['total_checked'])) * 100:.1f}% eval budget saved!)"
        )
        lines.append(
            f"- **Frozen Active Suite ({len(kernel_out['final_suite']['case_ids'])} tests, hash=`{kernel_out['final_suite']['suite_hash']}`)**: "
            f"`{', '.join(kernel_out['final_suite']['case_ids'])}`"
        )
        lines.append(
            f"- **Valid Frameworks**: {len(self.archive.valid_records())} / {len(self.archive.records)} | "
            f"**Pareto Frontier**: {len(front)} | **Exact 3D Hypervolume**: `{self.archive.hypervolume():.4f}` | "
            f"**Blind OOD & CAS Promoted**: {len(promos)}/{len(front)}"
        )
        lines.append(
            f"- **Dual-Witness Knowledge Refinery**: established={rstats['established']}, "
            f"single={rstats['single_witness']}, revoked={rstats['revoked']}, obs_files={rstats['unique_obs_files']} | "
            f"**RLVR Trajectories Exported**: {rlvr_count}"
        )
        lines.append("")

        lines.append("## 2. Seed Baseline Deadlock Audit (Gen 0)")
        lines.append("| Seed | Canonical Pass | Hard Gates | Exposed Deadlock Root Causes |")
        lines.append("| :--- | :---: | :---: | :--- |")
        for s in kernel_out["seed_summaries"]:
            causes = ", ".join(s["failed_root_causes"]) if s["failed_root_causes"] else "None"
            lines.append(
                f"| `{s['name']}` | {s['canonical_passed']} | {'PASS' if s['passed_hard_gates'] else 'FAIL'} | `{causes}` |"
            )
        lines.append("")

        lines.append("## 3. Discovered Pareto Frontier & Blind OOD Gate")
        lines.append(
            "| Genome ID | Paradigm | Threads | SM Partition | Hooks (sync/coop/sm_cnt) | Signal / Wait | Backoff (ns) | React P99 (us) | Main Slow P99 (%) | Host Ratio | SM % | Intrusive | Blind OOD | Objectives (lat, main, res) |"
        )
        lines.append(
            "| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
        )
        for rec in front:
            g = rec.genome
            p = rec.perf
            assert p is not None
            hooks = f"{int(g.sync_yield_hook)}/{int(g.coop_yield_hook)}/{int(g.sm_count_hook)}"
            sm_part = (
                f"{g.sm_partition_mode}({g.green_ctx_side_sms})"
                if g.sm_partition_mode != "none"
                else "none"
            )
            o_res = ood.get(rec.genome_id, {})
            ood_str = f"{o_res.get('passed_count', 0)}/{o_res.get('total', 0)} " + (
                "PASS" if o_res.get("passed") else "FAIL"
            )
            lines.append(
                f"| `{rec.genome_id}` | `{g.paradigm}` | {g.side_threads} | `{sm_part}` | `{hooks}` | "
                f"`{g.hbm_signal_mode}` / `{g.hbm_wait_mode}` | {g.poll_backoff_ns} | "
                f"{p.react_p99_us:.2f} | {p.main_slowdown_p99_pct:.2f}% | {p.host_launch_ratio:.4f} | "
                f"{p.sm_footprint_pct:.3f}% | {rec.static_audit.intrusiveness_score:.2f} | `{ood_str}` | "
                f"`({rec.objectives[0]:.3f}, {rec.objectives[1]:.3f}, {rec.objectives[2]:.3f})` |"
            )
        lines.append("")

        lines.append("## 4. Outer Meta-RSI Log (EvoX Strategy Evolution + RQGM Red Team)")
        lines.append(
            "| Epoch | Gen | Strategy ID | EvoX J(S\\|D) | Policy Action | RQGM Red Attack Injected | Exposed | Laws (Est/Rev) | HV Before -> After |"
        )
        lines.append("| :---: | :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: |")
        for m in self.meta.epoch_logs:
            exposed = m.adversarial_impact.get("exposed_champions", 0)
            lines.append(
                f"| {m.epoch} | {m.generation} | `{m.strategy_id}` | `{m.evox_j_score:.4f}` | "
                f"`{m.policy_action}` | `{m.adversarial_injected or '-'}` | {exposed} | "
                f"{m.established_laws}/{m.revoked_laws} | `{m.hypervolume_before:.4f} -> {m.hypervolume_after:.4f}` |"
            )
        lines.append("")

        lines.append("## 5. Dual-Witness Knowledge Refinery Cards (Provenance + Refutation-First)")
        for card in rstate["cards"]:
            lines.append(
                f"- **`[{card['status'].upper()}] {card['claim_id']}`** "
                f"*(witnesses={card['witness_count']}, failures={card['observed_failures']}, `{card['provenance']}`)*: "
                f"{card['law']}"
            )
        lines.append("")

        if kernel_out["latest_scratchpad"]:
            pad = kernel_out["latest_scratchpad"]
            lines.append("## 6. Final 3-Layer Online Meta-Scratchpad (ShinkaEvolve)")
            for ins in pad["global_insights"]:
                lines.append(f"- **Insight**: {ins}")
            for rec_txt in pad["implementation_recommendations"]:
                lines.append(f"- **Action**: {rec_txt}")
            lines.append("")

        lines.append("## 7. CAS Atomically Promoted CUDA C++ Bundles")
        for pr in promos:
            lines.append(
                f"- `{pr['promotion_id']}` (genome=`{pr['genome_id']}`, suite=`{pr['suite_hash']}`): "
                f"`{pr['artifact_paths'].get('cuda_source', '')}`"
            )
        lines.append("")
        return "\n".join(lines)
