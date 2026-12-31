"""Inner-loop Proposer v2: KernelEvolve Universal Operator + AdaEvolve L1/L3 + Conditional KB Retrieval.

Upgrades from RSI Academic Survey:
- Meta KernelEvolve (Ch. 0.2 Trade-off #2 & #3):
  * Context-aware Universal Operator jointly resolving coupled deadlock + latency + resource
    trade-offs in one unified edit, rather than artificially splitting Debug vs. Improve.
  * Two-Stage Conditional Retrieval: diagnose failing root causes & perf bottlenecks first,
    then pull only matching established cards from the Knowledge Refinery + sibling failures
    from SQLite lineage.
- UC Berkeley AdaEvolve (Ch. 6.2):
  * Modulates mutation breadth using L1 island exploration intensity I_t^(k).
  * Triggers L3 System-2 Meta-Guidance (bold structural paradigm leaps) on global stagnation.
- Sakana AI ShinkaEvolve (Ch. 6.1):
  * Consumes cross-island diverse Inspirations and 3-layer Online Meta-Scratchpad.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import random
from typing import Any, Dict, List, Optional, Tuple

from rsi.core.genome import ConcurrencyGenome, GENE_SPACE, PARADIGMS
from rsi.eval.evaluator import EvaluationRecord
from rsi.interface import MetaScratchpad, SearchStrategySpec


OPERATOR_NAMES: Tuple[str, ...] = (
    "universal_context_op",
    "causal_deadlock_fix",
    "bottleneck_perf_tune",
    "cross_paradigm_crossover",
    "paradigm_pivot",
    "sm_and_hook_minimization",
    "system2_meta_guidance",
    "exploratory_mutation",
)


class LLMProposerAdapter(ABC):
    """Pluggable adapter for hooking external frontier LLMs (GPT / Claude / Gemini / local)."""

    @abstractmethod
    def propose(
        self,
        parent: EvaluationRecord,
        conditional_cards: List[Dict[str, Any]],
        sibling_failures: List[Dict[str, Any]],
        scratchpad: Optional[MetaScratchpad],
        inspirations: List[EvaluationRecord],
        generation: int,
    ) -> Optional[ConcurrencyGenome]:
        """Return a proposed child genome or None to fall back to built-in causal engine."""


class CausalEvolutionProposer:
    """v2 Hypothesis-driven proposer supporting EvoX strategy specs & Universal Context Operator."""

    def __init__(
        self,
        *,
        min_green_ctx_sms: int = 8,
        seed: int = 123,
        llm_adapter: Optional[LLMProposerAdapter] = None,
    ):
        self.min_green_ctx_sms = min_green_ctx_sms
        self.rng = random.Random(seed)
        self.llm_adapter = llm_adapter
        self.strategy = SearchStrategySpec()
        self._seq = 0

    def apply_strategy(self, strategy: SearchStrategySpec) -> None:
        self.strategy = strategy

    def _next_name(self, prefix: str, gen: int) -> str:
        self._seq += 1
        return f"g{gen:03d}_{prefix}_{self._seq:03d}"

    def propose_from_context(
        self,
        *,
        parent: EvaluationRecord,
        inspirations: List[EvaluationRecord],
        conditional_cards: List[Dict[str, Any]],
        sibling_failures: List[Dict[str, Any]],
        scratchpad: Optional[MetaScratchpad],
        explore_intensity: float,
        system2_trigger: bool,
        generation: int,
    ) -> ConcurrencyGenome:
        """Propose a child genome conditioned on AdaEvolve I_t^(k), L3 System-2, Refinery & SQL siblings."""
        if self.llm_adapter is not None:
            llm_child = self.llm_adapter.propose(
                parent,
                conditional_cards,
                sibling_failures,
                scratchpad,
                inspirations,
                generation,
            )
            if llm_child is not None:
                return llm_child.normalized(self.min_green_ctx_sms)

        # AdaEvolve L3: Global stagnation invokes System-2 Meta-Guidance (structural leap)
        if system2_trigger:
            return self._op_system2_meta_guidance(
                parent, inspirations, conditional_cards, scratchpad, generation
            ).normalized(self.min_green_ctx_sms)

        op = self._select_operator(parent, explore_intensity, bool(inspirations))
        if op == "universal_context_op":
            child = self._op_universal_context(
                parent, inspirations, conditional_cards, sibling_failures, generation
            )
        elif op == "causal_deadlock_fix":
            child = self._op_causal_deadlock_fix(parent, generation)
        elif op == "bottleneck_perf_tune":
            child = self._op_bottleneck_perf_tune(parent, generation)
        elif op == "cross_paradigm_crossover" and inspirations:
            child = self._op_inspiration_crossover(parent, inspirations, generation)
        elif op == "paradigm_pivot":
            child = self._op_paradigm_pivot(parent, conditional_cards, generation)
        elif op == "sm_and_hook_minimization":
            child = self._op_sm_and_hook_minimization(parent, generation)
        else:
            num_genes = 3 if explore_intensity > 0.55 else 2
            child = self._op_exploratory_mutation(parent, generation, num_genes=num_genes)

        return child.normalized(self.min_green_ctx_sms)

    def _select_operator(
        self,
        parent: EvaluationRecord,
        explore_intensity: float,
        has_inspirations: bool,
    ) -> str:
        s = self.strategy
        weights: Dict[str, float] = {
            "universal_context_op": s.universal_op_prob,
            "causal_deadlock_fix": 0.22 if not parent.all_torture_passed else 0.02,
            "bottleneck_perf_tune": 0.06 if not parent.all_torture_passed else 0.22,
            "cross_paradigm_crossover": s.crossover_prob if has_inspirations else 0.0,
            "sm_and_hook_minimization": s.prune_prob * (1.4 if parent.all_torture_passed else 0.4),
            "paradigm_pivot": s.pivot_prob * (0.6 + explore_intensity * 1.4),
            "exploratory_mutation": 0.06 + 0.25 * explore_intensity,
        }
        ops = list(weights.keys())
        probs = [max(0.005, weights[o]) for o in ops]
        return self.rng.choices(ops, weights=probs, k=1)[0]

    def _op_universal_context(
        self,
        parent: EvaluationRecord,
        inspirations: List[EvaluationRecord],
        conditional_cards: List[Dict[str, Any]],
        sibling_failures: List[Dict[str, Any]],
        generation: int,
    ) -> ConcurrencyGenome:
        """KernelEvolve Universal Operator: jointly resolve coupled correctness + latency + footprint."""
        g = parent.genome.clone(
            name=self._next_name("univ", generation),
            operator_used="universal_context_op",
            generation=generation,
        )
        actions: List[str] = []
        failed_sibling_ops = {sf.get("root_cause_tag") for sf in sibling_failures}

        # Step 1: Apply conditional knowledge cards matching current parent's failures
        causes = list(parent.failed_root_causes)
        for card in conditional_cards:
            tag = card.get("root_cause_tag", "")
            if tag in causes or card.get("status") == "established":
                applied = self._apply_law_repair(g, tag)
                if applied:
                    actions.append(applied)

        # If any failure cause still unaddressed, repair top cause directly
        for cause in causes[:2]:
            applied = self._apply_law_repair(g, cause)
            if applied and applied not in actions:
                actions.append(applied)

        # Step 2: Simultaneously optimize coupled perf & resource genes in the same edit!
        tags = parent.perf.bottleneck_tags if parent.perf else []
        if "POLLING_L2_CONTENTION" in tags or g.poll_backoff_ns == 0:
            g.poll_backoff_ns = self.rng.choice([100, 200, 500])
            actions.append(f"backoff={g.poll_backoff_ns}ns")
        elif "HIGH_P99_REACT_LATENCY" in tags:
            g.poll_backoff_ns = self.rng.choice([50, 100, 200])
            g.hbm_wait_mode = "stream_wait_value64"
            actions.append(f"low_lat_wait+backoff={g.poll_backoff_ns}ns")
        else:
            # Fine Pareto step + minimal footprint cleanup
            if g.side_threads > 1:
                g.side_threads = 1
                actions.append("threads=1")
            if g.side_regs_per_thread > 16:
                g.side_regs_per_thread = 16
                actions.append("regs=16")
            if g.side_smem_bytes > 0:
                g.side_smem_bytes = 0
                actions.append("smem=0")
            if g.hbm_wait_mode != "stream_wait_value64" and self.rng.random() < 0.7:
                g.hbm_wait_mode = "stream_wait_value64"
                actions.append("wait=stream_wait_value64")
            else:
                g.poll_backoff_ns = self.rng.choice([50, 100, 200, 500, 1000, 2000])
                actions.append(f"sweep_backoff={g.poll_backoff_ns}ns")

        # Step 3: Borrow inspiration if sibling failures indicate local dead end
        if inspirations and (failed_sibling_ops or self.rng.random() < 0.3):
            insp = self.rng.choice(inspirations).genome
            if insp.sm_partition_mode == "green_ctx_complementary" and g.sm_partition_mode == "none":
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.coop_yield_hook = False
                actions.append(f"insp_green_ctx({insp.genome_id()[:6]})")

        if g.sm_partition_mode == "green_ctx_complementary" and g.coop_yield_hook:
            g.coop_yield_hook = False
            actions.append("drop_redundant_coop_hook")

        g.hypothesis = (
            f"Universal Context Op (cards={len(conditional_cards)}, siblings={len(sibling_failures)}): "
            + (", ".join(actions) if actions else "fine joint trade-off refinement")
        )
        return g

    def _op_system2_meta_guidance(
        self,
        parent: EvaluationRecord,
        inspirations: List[EvaluationRecord],
        conditional_cards: List[Dict[str, Any]],
        scratchpad: Optional[MetaScratchpad],
        generation: int,
    ) -> ConcurrencyGenome:
        """AdaEvolve L3 System-2 Meta-Guidance: deliberate high-level architectural jump on stagnation."""
        g = parent.genome.clone(
            name=self._next_name("sys2", generation),
            operator_used="system2_meta_guidance",
            generation=generation,
        )
        # Deliberately explore under-represented hybrid architectures (e.g., P4/P5 + GreenCtx, or minimal-backoff P2)
        template = self.rng.choice(
            [
                "hybrid_p4_cond_graph_green_ctx",
                "hybrid_p5_dormant_waitvalue_green_ctx",
                "hybrid_p3_cdp2_green_ctx",
                "ultra_lean_p2_zero_redundant_hooks",
            ]
        )
        g.side_threads = 1
        g.side_regs_per_thread = 16
        g.side_smem_bytes = 0
        g.side_stream_flags = "non_blocking"
        g.side_stream_priority = "high"
        g.hbm_signal_mode = "kernel_1t_gpu_atomic_seq"
        g.hbm_wait_mode = "stream_wait_value64"
        g.sm_partition_mode = "green_ctx_complementary"
        g.green_ctx_side_sms = self.min_green_ctx_sms
        g.hw_queue_isolation = "green_ctx_queue"
        g.sm_count_hook = True
        g.sync_yield_hook = True
        g.coop_yield_hook = False
        g.stream0_policy = "none"
        g.ready_handshake = True

        if template == "hybrid_p4_cond_graph_green_ctx":
            g.paradigm = "P4_cond_graph"
            g.idle_exit_us = 0
            g.rearm_mode = "host_eager"
            g.poll_backoff_ns = self.rng.choice([100, 500, 2000])
        elif template == "hybrid_p5_dormant_waitvalue_green_ctx":
            g.paradigm = "P5_hybrid_dormant"
            g.idle_exit_us = self.rng.choice([300, 600, 1500])
            g.rearm_mode = "hw_wait_value_wakeup"
            g.poll_backoff_ns = self.rng.choice([50, 200, 500])
        elif template == "hybrid_p3_cdp2_green_ctx":
            g.paradigm = "P3_cdp2_tail"
            g.cdp_epoch_us = self.rng.choice([100, 250])
            g.idle_exit_us = 0
            g.rearm_mode = "host_eager"
            g.poll_backoff_ns = self.rng.choice([100, 500])
        else:
            g.paradigm = "P2_green_ctx"
            g.idle_exit_us = 0
            g.rearm_mode = self.rng.choice(["host_eager", "hw_wait_value_wakeup"])
            g.poll_backoff_ns = self.rng.choice([0, 50, 100, 200, 500, 2000])

        rec_cnt = len(scratchpad.implementation_recommendations) if scratchpad else 0
        g.hypothesis = (
            f"AdaEvolve L3 System-2 Meta-Guidance ({template}, scratchpad_recs={rec_cnt}, "
            f"established_cards={len(conditional_cards)}) to break global stagnation plateau."
        )
        return g

    def _apply_law_repair(self, g: ConcurrencyGenome, cause: str) -> Optional[str]:
        if cause == "D1_STREAM0_IMPLICIT_SYNC":
            g.side_stream_flags = "non_blocking"
            return "fix_D1(non_blocking)"
        if cause == "D2_HYPERQ_HOL_BLOCKING":
            g.ready_handshake = True
            g.side_stream_priority = "high"
            if g.paradigm in ("P3_cdp2_tail", "P4_cond_graph", "P5_hybrid_dormant") or g.rearm_mode == "hw_wait_value_wakeup":
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                return "fix_D2(green_ctx_queue)"
            g.hw_queue_isolation = "priority_split"
            return "fix_D2(ready+priority)"
        if cause in ("D3_DEVICE_SYNC_DEADLOCK", "D3_REARM_RACE_DEADLOCK"):
            g.sync_yield_hook = True
            g.ready_handshake = True
            return "fix_D3(sync_yield+ready)"
        if cause == "D4_SM_SATURATION_STARVATION":
            g.sm_partition_mode = "green_ctx_complementary"
            g.green_ctx_side_sms = self.min_green_ctx_sms
            g.hw_queue_isolation = "green_ctx_queue"
            g.sm_count_hook = True
            g.ready_handshake = True
            return "fix_D4(green_ctx_complementary)"
        if cause == "D5_COOP_SM_COUNT_MISMATCH":
            g.sm_count_hook = True
            return "fix_D5(sm_count_hook)"
        if cause == "D5_COOP_SM_RESIDENCY_DEADLOCK":
            if self.rng.random() < 0.5:
                g.coop_yield_hook = True
                return "fix_D5(coop_yield_hook)"
            g.sm_partition_mode = "green_ctx_complementary"
            g.green_ctx_side_sms = self.min_green_ctx_sms
            g.hw_queue_isolation = "green_ctx_queue"
            g.sm_count_hook = True
            return "fix_D5(green_ctx+sm_count)"
        if cause == "D5_HANDWRITTEN_BARRIER_UNHOOKED":
            g.sm_partition_mode = "green_ctx_complementary"
            g.green_ctx_side_sms = self.min_green_ctx_sms
            g.hw_queue_isolation = "green_ctx_queue"
            g.sm_count_hook = True
            g.coop_yield_hook = False
            return "fix_ADV_D5(green_ctx+sm_count)"
        if cause == "D6_GRAPH_STATIC_SEQ_STALL":
            g.hbm_signal_mode = "kernel_1t_gpu_atomic_seq"
            return "fix_D6(gpu_atomic_seq)"
        if cause == "D6_GRAPH_DORMANT_NO_WAKEUP":
            if g.paradigm == "P5_hybrid_dormant":
                g.rearm_mode = "hw_wait_value_wakeup"
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.sync_yield_hook = True
                return "fix_D6(gpu_waitvalue_wakeup)"
            g.idle_exit_us = 0
            g.rearm_mode = "host_eager"
            g.sync_yield_hook = True
            return "fix_D6(keep_resident)"
        return None

    def _op_causal_deadlock_fix(
        self, parent: EvaluationRecord, generation: int
    ) -> ConcurrencyGenome:
        causes = parent.failed_root_causes
        if not causes:
            return self._op_bottleneck_perf_tune(parent, generation)
        cause = self.rng.choice(causes)
        g = parent.genome.clone(
            name=self._next_name("fix", generation),
            operator_used="causal_deadlock_fix",
            generation=generation,
        )
        applied = self._apply_law_repair(g, cause) or f"generic_fix({cause})"
        g.hypothesis = f"Targeted causal repair for {cause}: {applied}."
        return g

    def _op_bottleneck_perf_tune(
        self, parent: EvaluationRecord, generation: int
    ) -> ConcurrencyGenome:
        g = parent.genome.clone(
            name=self._next_name("tune", generation),
            operator_used="bottleneck_perf_tune",
            generation=generation,
        )
        tags = parent.perf.bottleneck_tags if parent.perf else []
        if "POLLING_L2_CONTENTION" in tags:
            g.poll_backoff_ns = self.rng.choice([100, 200, 500])
            g.side_threads = 1
            g.hypothesis = f"Reduce polling L2 contention via backoff={g.poll_backoff_ns}ns + 1 thread."
        elif "HIGH_P99_REACT_LATENCY" in tags or "SM_STARVATION_TAIL_SPIKE" in tags:
            g.poll_backoff_ns = self.rng.choice([50, 100, 200])
            g.hbm_wait_mode = "stream_wait_value64"
            g.hypothesis = f"Cut P99 react latency via backoff={g.poll_backoff_ns}ns + cuStreamWaitValue64."
        else:
            choice = self.rng.choice(["backoff", "wait_mode", "rearm", "cdp_epoch"])
            if choice == "backoff":
                g.poll_backoff_ns = self.rng.choice([0, 50, 100, 200, 500, 1000, 2000])
                g.hypothesis = f"Pareto sweep poll_backoff_ns={g.poll_backoff_ns}ns."
            elif choice == "wait_mode":
                g.hbm_wait_mode = (
                    "stream_wait_value64" if g.hbm_wait_mode == "kernel_1t_spin" else "kernel_1t_spin"
                )
                g.hypothesis = f"Toggle main wait primitive to {g.hbm_wait_mode}."
            elif choice == "rearm":
                g.rearm_mode = self.rng.choice(["host_eager", "hw_wait_value_wakeup"])
                g.hypothesis = f"Evaluate rearm_mode={g.rearm_mode}."
            else:
                g.cdp_epoch_us = self.rng.choice([50, 100, 250])
                g.hypothesis = f"Tune CDP2 epoch={g.cdp_epoch_us}us."
        return g

    def _op_inspiration_crossover(
        self,
        parent: EvaluationRecord,
        inspirations: List[EvaluationRecord],
        generation: int,
    ) -> ConcurrencyGenome:
        donor_rec = self.rng.choice(inspirations)
        ga, gb = parent.genome, donor_rec.genome
        child = ga.clone(
            name=self._next_name("xover", generation),
            operator_used="cross_paradigm_crossover",
            generation=generation,
            extra_parent_id=gb.genome_id(),
        )
        if self.rng.random() < 0.5:
            child.hbm_signal_mode = gb.hbm_signal_mode
            child.hbm_wait_mode = gb.hbm_wait_mode
            child.poll_backoff_ns = gb.poll_backoff_ns
            child.side_threads = min(ga.side_threads, gb.side_threads)
            child.side_regs_per_thread = min(ga.side_regs_per_thread, gb.side_regs_per_thread)
            child.hypothesis = f"Cross-island splice of {gb.paradigm} HBM protocol onto {ga.paradigm}."
        else:
            child.sm_partition_mode = gb.sm_partition_mode
            child.green_ctx_side_sms = gb.green_ctx_side_sms
            child.sm_count_hook = gb.sm_count_hook
            child.hw_queue_isolation = gb.hw_queue_isolation
            child.sync_yield_hook = ga.sync_yield_hook or gb.sync_yield_hook
            child.ready_handshake = ga.ready_handshake or gb.ready_handshake
            child.hypothesis = f"Cross-island transplant of {gb.paradigm} isolation onto {ga.paradigm}."
        return child

    def _op_paradigm_pivot(
        self,
        parent: EvaluationRecord,
        conditional_cards: List[Dict[str, Any]],
        generation: int,
    ) -> ConcurrencyGenome:
        target = self.rng.choice([p for p in PARADIGMS if p != parent.genome.paradigm])
        g = parent.genome.clone(
            name=self._next_name("pivot", generation),
            operator_used="paradigm_pivot",
            generation=generation,
        )
        g.paradigm = target
        for card in conditional_cards:
            if card.get("status") == "established":
                self._apply_law_repair(g, card.get("root_cause_tag", ""))
        if target == "P2_green_ctx":
            g.sm_partition_mode = "green_ctx_complementary"
            g.green_ctx_side_sms = self.min_green_ctx_sms
            g.hw_queue_isolation = "green_ctx_queue"
            g.sm_count_hook = True
            g.coop_yield_hook = False
        elif target == "P5_hybrid_dormant":
            g.idle_exit_us = self.rng.choice([300, 600, 1500])
            g.rearm_mode = "hw_wait_value_wakeup"
        elif target == "P3_cdp2_tail":
            g.cdp_epoch_us = self.rng.choice([50, 100, 250])
        g.hypothesis = f"Paradigm pivot {parent.genome.paradigm} -> {target} inheriting established laws."
        return g

    def _op_sm_and_hook_minimization(
        self, parent: EvaluationRecord, generation: int
    ) -> ConcurrencyGenome:
        g = parent.genome.clone(
            name=self._next_name("prune", generation),
            operator_used="sm_and_hook_minimization",
            generation=generation,
        )
        pruned: List[str] = []
        if g.side_threads > 1:
            g.side_threads = 1
            pruned.append("threads=1")
        if g.side_regs_per_thread > 16:
            g.side_regs_per_thread = 16
            pruned.append("regs=16")
        if g.side_smem_bytes > 0:
            g.side_smem_bytes = 0
            pruned.append("smem=0")
        if g.sm_partition_mode == "green_ctx_complementary" and g.coop_yield_hook:
            g.coop_yield_hook = False
            pruned.append("drop_coop_hook")
        if g.stream0_policy != "none" and g.side_stream_flags == "non_blocking":
            g.stream0_policy = "none"
            pruned.append("stream0_policy=none")
        if g.sm_partition_mode == "green_ctx_complementary" and g.green_ctx_side_sms > self.min_green_ctx_sms:
            g.green_ctx_side_sms = self.min_green_ctx_sms
            pruned.append(f"side_sms={self.min_green_ctx_sms}")
        if not pruned:
            g.poll_backoff_ns = self.rng.choice([100, 200, 500, 1000])
            pruned.append(f"backoff={g.poll_backoff_ns}ns")
        g.hypothesis = f"Resource & hook minimization: {', '.join(pruned)}."
        return g

    def _op_exploratory_mutation(
        self, parent: EvaluationRecord, generation: int, *, num_genes: int = 2
    ) -> ConcurrencyGenome:
        g = parent.genome.clone(
            name=self._next_name("explore", generation),
            operator_used="exploratory_mutation",
            generation=generation,
        )
        mutable_keys = [k for k in GENE_SPACE.keys() if k != "paradigm"]
        chosen = self.rng.sample(mutable_keys, k=min(num_genes, len(mutable_keys)))
        changes = []
        for key in chosen:
            val = self.rng.choice(GENE_SPACE[key])
            setattr(g, key, val)
            changes.append(f"{key}={val}")
        g.hypothesis = f"Exploratory mutation: {', '.join(changes)}."
        return g
