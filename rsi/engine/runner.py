"""Dual-loop RSI orchestrator combining Inner Solution Evolution and Outer Meta-RSI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from rsi.backends.base import ExecutionBackend
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle
from rsi.core.genome import build_seed_genomes
from rsi.engine.archive import ParetoMapElitesArchive
from rsi.engine.meta_evolver import MetaEvolver
from rsi.engine.proposer import CausalEvolutionProposer, LLMProposerAdapter
from rsi.eval.evaluator import SingleGpuEvaluator


@dataclass
class RsiConfig:
    generations: int = 40
    batch_size: int = 4
    meta_interval: int = 10
    enable_adversarial: bool = True
    seed: int = 42
    output_dir: str = "outputs/rsi_run"


class RsiRunner:
    """Executes the full dual-loop RSI search and exports Pareto CUDA implementations + report."""

    def __init__(
        self,
        backend: ExecutionBackend,
        config: RsiConfig,
        *,
        llm_adapter: Optional[LLMProposerAdapter] = None,
    ):
        self.backend = backend
        self.config = config
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.evaluator = SingleGpuEvaluator(backend, eval_seed=config.seed)
        self.archive = ParetoMapElitesArchive()
        self.proposer = CausalEvolutionProposer(
            min_green_ctx_sms=backend.gpu_profile.green_ctx_min_sms,
            seed=config.seed + 7,
            llm_adapter=llm_adapter,
        )
        self.meta = MetaEvolver(
            knowledge_path=self.out_dir / "single_gpu_deadlock_laws.json"
        )

    def run(self) -> Dict[str, Any]:
        # -------------------- Phase 0: Evaluate Initial Seeds (Naive + P1..P5) --------------------
        seeds = build_seed_genomes(
            min_green_ctx_sms=self.backend.gpu_profile.green_ctx_min_sms
        )
        seed_summaries = []
        for g in seeds:
            rec = self.evaluator.evaluate(g)
            self.archive.add(rec)
            seed_summaries.append(
                {
                    "name": g.name,
                    "genome_id": rec.genome_id,
                    "canonical_passed": f"{rec.canonical_passed}/{rec.canonical_total}",
                    "failed_root_causes": rec.failed_root_causes,
                    "passed_hard_gates": rec.passed_hard_gates,
                }
            )

        # Initial distillation from seed deadlocks so Gen 1 already starts with evidence
        self.meta.distill_hardware_laws(self.archive)
        self.archive.history.append(
            {
                "generation": 0,
                "evaluated": len(self.archive.records),
                "valid": len(self.archive.valid_records()),
                "pareto_size": len(self.archive.pareto_front()),
                "hypervolume": self.archive.hypervolume(),
                "active_torture_cases": len(self.evaluator.active_torture_suite()),
            }
        )

        # -------------------- Main Dual-Loop RSI Iterations --------------------
        for gen in range(1, self.config.generations + 1):
            for _ in range(self.config.batch_size):
                cand = self.proposer.propose(
                    self.archive, self.meta.distilled_laws, generation=gen
                )
                rec = self.evaluator.evaluate(cand)
                improved, delta_hv = self.archive.add(rec)
                self.meta.record_inner_step(cand.operator_used, delta_hv, improved)

            self.archive.history.append(
                {
                    "generation": gen,
                    "evaluated": len(self.archive.records),
                    "valid": len(self.archive.valid_records()),
                    "pareto_size": len(self.archive.pareto_front()),
                    "hypervolume": self.archive.hypervolume(),
                    "active_torture_cases": len(self.evaluator.active_torture_suite()),
                }
            )

            # Trigger Outer Meta-RSI every `meta_interval` generations
            if self.config.meta_interval > 0 and (gen % self.config.meta_interval == 0):
                self.meta.run_meta_epoch(
                    generation=gen,
                    archive=self.archive,
                    evaluator=self.evaluator,
                    proposer=self.proposer,
                    enable_adversarial=self.config.enable_adversarial,
                )

        # Final invariant distillation & artifact exports
        self.meta.distill_hardware_laws(self.archive)
        self.archive.save_json(self.out_dir / "archive.json")

        # Export real CUDA C++ extension bundles for every Pareto-optimal framework
        cuda_out = self.out_dir / "pareto_cuda"
        emitted_bundles: List[Dict[str, str]] = []
        for rec in self.archive.pareto_front():
            bundle = emit_cuda_extension_bundle(rec.genome, cuda_out)
            bundle["genome_id"] = rec.genome_id
            bundle["name"] = rec.genome.name
            emitted_bundles.append(bundle)

        report_md = self._build_markdown_report(seed_summaries, emitted_bundles)
        report_path = self.out_dir / "rsi_report.md"
        report_path.write_text(report_md, encoding="utf-8")

        summary = {
            "config": asdict(self.config),
            "backend": self.backend.backend_name,
            "gpu_profile": self.backend.gpu_profile.name,
            "total_evaluated": len(self.archive.records),
            "valid_solutions": len(self.archive.valid_records()),
            "active_torture_cases": [c.case_id for c in self.evaluator.active_torture_suite()],
            "final_hypervolume": self.archive.hypervolume(),
            "pareto_count": len(self.archive.pareto_front()),
            "laws_distilled": len(self.meta.distilled_laws),
            "meta_epochs": self.meta.logs_as_dicts(),
            "seed_summaries": seed_summaries,
            "emitted_bundles": emitted_bundles,
            "report_path": str(report_path),
        }
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    def _build_markdown_report(
        self,
        seed_summaries: List[Dict[str, Any]],
        emitted_bundles: List[Dict[str, str]],
    ) -> str:
        lines: List[str] = []
        prof = self.backend.gpu_profile
        front = self.archive.pareto_front()

        lines.append(f"# Single-GPU Concurrency RSI Report ({prof.name} / {self.backend.backend_name})")
        lines.append("")
        lines.append("## 1. Run Summary")
        lines.append(f"- **Backend**: `{self.backend.backend_name}` | **GPU Profile**: `{prof.name}` ({prof.total_sms} SMs, min GreenCtx={prof.green_ctx_min_sms} SMs)")
        lines.append(f"- **Generations**: {self.config.generations} × batch {self.config.batch_size} | **Unique Evaluated Genomes**: {len(self.archive.records)}")
        lines.append(f"- **Final Active Torture Suite ({len(self.evaluator.active_torture_suite())} tests)**: `{', '.join(c.case_id for c in self.evaluator.active_torture_suite())}`")
        lines.append(f"- **Valid Zero-Deadlock Frameworks**: {len(self.archive.valid_records())} | **Pareto Frontier Size**: {len(front)} | **Exact 3D Hypervolume**: `{self.archive.hypervolume():.4f}`")
        lines.append("")

        lines.append("## 2. Seed Baseline Deadlock Audit (Gen 0)")
        lines.append("| Seed | Canonical Pass | Hard Gates | Exposed Deadlock Root Causes |")
        lines.append("| :--- | :---: | :---: | :--- |")
        for s in seed_summaries:
            causes = ", ".join(s["failed_root_causes"]) if s["failed_root_causes"] else "None"
            lines.append(
                f"| `{s['name']}` | {s['canonical_passed']} | {'PASS' if s['passed_hard_gates'] else 'FAIL'} | `{causes}` |"
            )
        lines.append("")

        lines.append("## 3. Discovered Pareto-Optimal Concurrency Frameworks")
        lines.append(
            "| Genome ID | Paradigm | Threads | SM Partition | Hooks (sync/coop/sm_cnt) | Signal / Wait | Backoff (ns) | React P99 (us) | Main Slow P99 (%) | Host Launch Ratio | SM % | Intrusive | Objectives (lat, main, res) |"
        )
        lines.append(
            "| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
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
            lines.append(
                f"| `{rec.genome_id}` | `{g.paradigm}` | {g.side_threads} | `{sm_part}` | `{hooks}` | "
                f"`{g.hbm_signal_mode}` / `{g.hbm_wait_mode}` | {g.poll_backoff_ns} | "
                f"{p.react_p99_us:.2f} | {p.main_slowdown_p99_pct:.2f}% | {p.host_launch_ratio:.4f} | "
                f"{p.sm_footprint_pct:.3f}% | {rec.static_audit.intrusiveness_score:.2f} | "
                f"`({rec.objectives[0]:.3f}, {rec.objectives[1]:.3f}, {rec.objectives[2]:.3f})` |"
            )
        lines.append("")

        lines.append("## 4. Outer Meta-RSI Co-Evolution Log")
        lines.append("| Meta Epoch | Gen | Laws | Adversarial Test Injected | Exposed Old Champions | Policy Action | HV Before -> After |")
        lines.append("| :---: | :---: | :---: | :--- | :---: | :--- | :---: |")
        for m in self.meta.epoch_logs:
            exposed = m.adversarial_impact.get("exposed_champions", 0)
            lines.append(
                f"| {m.epoch} | {m.generation} | {m.laws_distilled} | `{m.adversarial_injected or '-'}` | "
                f"{exposed} | `{m.policy_action}` | `{m.hypervolume_before:.4f} -> {m.hypervolume_after:.4f}` |"
            )
        lines.append("")

        lines.append("## 5. Distilled Single-GPU Deadlock Laws")
        for law in self.meta.distilled_laws:
            lines.append(
                f"- **`{law['root_cause_tag']}`** *(observed {law['observed_failures']}x, `{law['provenance']}`)*: {law['law']}"
            )
        lines.append("")

        lines.append("## 6. Emitted Real CUDA C++ Implementations")
        for b in emitted_bundles:
            lines.append(f"- `{b['genome_id']}` (`{b['name']}`): `{b['cuda_source']}` + `{b['hook_shim']}`")
        lines.append("")
        return "\n".join(lines)
