"""Inner-loop Proposer: Causal deadlock diagnosis, multi-operator evolution, and pluggable LLM adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod
import random
from typing import Any, Dict, List, Optional, Tuple

from rsi.core.genome import ConcurrencyGenome, GENE_SPACE, PARADIGMS
from rsi.engine.archive import ParetoMapElitesArchive
from rsi.eval.evaluator import EvaluationRecord


OPERATOR_NAMES: Tuple[str, ...] = (
    "causal_deadlock_fix",
    "bottleneck_perf_tune",
    "cross_paradigm_crossover",
    "paradigm_pivot",
    "sm_and_hook_minimization",
    "exploratory_mutation",
)


class LLMProposerAdapter(ABC):
    """Optional hook for plugging an external LLM API into the inner-loop proposer."""

    @abstractmethod
    def propose(
        self,
        parent: EvaluationRecord,
        distilled_laws: List[Dict[str, Any]],
        pareto_summary: List[Dict[str, Any]],
        generation: int,
    ) -> Optional[ConcurrencyGenome]:
        """Return a proposed child genome or None to fall back to local causal proposer."""


class CausalEvolutionProposer:
    """Hypothesis-driven evolutionary proposer weighted by Meta-RSI operator policy."""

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
        self.operator_weights: Dict[str, float] = {
            "causal_deadlock_fix": 0.30,
            "bottleneck_perf_tune": 0.22,
            "cross_paradigm_crossover": 0.16,
            "paradigm_pivot": 0.12,
            "sm_and_hook_minimization": 0.12,
            "exploratory_mutation": 0.08,
        }
        self._seq = 0

    def _next_name(self, prefix: str, gen: int) -> str:
        self._seq += 1
        return f"g{gen:03d}_{prefix}_{self._seq:03d}"

    def select_operator(self, parent: EvaluationRecord) -> str:
        """Select mutation operator using Meta-RSI policy weights biased by parent failure state."""
        weights = dict(self.operator_weights)
        if not parent.all_torture_passed:
            weights["causal_deadlock_fix"] *= 2.2
            weights["bottleneck_perf_tune"] *= 0.4
        else:
            weights["causal_deadlock_fix"] *= 0.25
            weights["bottleneck_perf_tune"] *= 1.6
            weights["sm_and_hook_minimization"] *= 1.5

        ops = list(weights.keys())
        probs = [max(0.01, weights[o]) for o in ops]
        return self.rng.choices(ops, weights=probs, k=1)[0]

    def propose(
        self,
        archive: ParetoMapElitesArchive,
        distilled_laws: List[Dict[str, Any]],
        generation: int,
    ) -> ConcurrencyGenome:
        """Select parent(s), diagnose deadlocks/bottlenecks, and propose a novel child genome."""
        pool = archive.top_k_for_parents(k=10)
        if not pool:
            raise RuntimeError("Archive is empty; seed genomes must be evaluated first.")

        # Try optional external LLM proposer first when configured
        if self.llm_adapter is not None:
            parent = self.rng.choice(pool)
            pareto_summary = [
                {
                    "id": r.genome_id,
                    "paradigm": r.genome.paradigm,
                    "objectives": r.objectives,
                }
                for r in archive.pareto_front()
            ]
            llm_child = self.llm_adapter.propose(parent, distilled_laws, pareto_summary, generation)
            if llm_child is not None and not archive.has_genome(llm_child.genome_id()):
                return llm_child.normalized(self.min_green_ctx_sms)

        # Try several attempts to generate an unseen structural configuration
        for _ in range(12):
            parent = self._select_parent(archive, pool)
            op = self.select_operator(parent)
            child = self._apply_operator(op, parent, pool, distilled_laws, generation)
            child = child.normalized(self.min_green_ctx_sms)
            if not archive.has_genome(child.genome_id()):
                return child

        # Guaranteed novelty fallback via targeted multi-gene exploration
        parent = self.rng.choice(pool)
        child = self._op_exploratory_mutation(parent, generation, num_genes=3)
        return child.normalized(self.min_green_ctx_sms)

    def _select_parent(
        self, archive: ParetoMapElitesArchive, pool: List[EvaluationRecord]
    ) -> EvaluationRecord:
        """UCB-style balance between Pareto elites and under-explored MAP-Elites niches."""
        if self.rng.random() < 0.65:
            return self.rng.choice(pool)
        # Prefer least-visited niches to maintain broad paradigm coverage
        niches = list(archive.niches.items())
        niches.sort(key=lambda kv: archive.niche_visits.get(kv[0], 1))
        top_rare = [rec for _, rec in niches[: max(2, len(niches) // 2)]]
        return self.rng.choice(top_rare)

    def _apply_operator(
        self,
        op: str,
        parent: EvaluationRecord,
        pool: List[EvaluationRecord],
        distilled_laws: List[Dict[str, Any]],
        generation: int,
    ) -> ConcurrencyGenome:
        if op == "causal_deadlock_fix":
            return self._op_causal_deadlock_fix(parent, generation)
        if op == "bottleneck_perf_tune":
            return self._op_bottleneck_perf_tune(parent, generation)
        if op == "cross_paradigm_crossover" and len(pool) >= 2:
            return self._op_cross_paradigm_crossover(parent, pool, generation)
        if op == "paradigm_pivot":
            return self._op_paradigm_pivot(parent, distilled_laws, generation)
        if op == "sm_and_hook_minimization":
            return self._op_sm_and_hook_minimization(parent, generation)
        return self._op_exploratory_mutation(parent, generation, num_genes=2)

    def _op_causal_deadlock_fix(
        self, parent: EvaluationRecord, generation: int
    ) -> ConcurrencyGenome:
        """Read exact Wait-For Graph root_cause_tag and synthesize a targeted architectural patch."""
        causes = parent.failed_root_causes
        if not causes:
            return self._op_bottleneck_perf_tune(parent, generation)

        cause = self.rng.choice(causes)
        g = parent.genome.clone(
            name=self._next_name("fix", generation),
            operator_used="causal_deadlock_fix",
            generation=generation,
        )

        if cause == "D1_STREAM0_IMPLICIT_SYNC":
            g.side_stream_flags = "non_blocking"
            g.stream0_policy = self.rng.choice(["per_thread_default", "redirect_non_blocking"])
            g.hypothesis = (
                "Fix D1 Stream 0 implicit global barrier by switching side stream to "
                f"cudaStreamNonBlocking and setting stream0_policy={g.stream0_policy}."
            )
        elif cause == "D2_HYPERQ_HOL_BLOCKING":
            if self.rng.random() < 0.55:
                g.ready_handshake = True
                g.side_stream_priority = "high"
                g.hw_queue_isolation = "priority_split"
                if g.rearm_mode == "hw_wait_value_wakeup":
                    g.rearm_mode = "host_eager"
                if g.paradigm in ("P3_cdp2_tail", "P4_cond_graph", "P5_hybrid_dormant"):
                    g.sm_partition_mode = "green_ctx_complementary"
                    g.green_ctx_side_sms = self.min_green_ctx_sms
                    g.hw_queue_isolation = "green_ctx_queue"
                    g.sm_count_hook = True
                g.hypothesis = (
                    "Fix D2 MAX_CONNECTIONS=1 HoL deadlock via startup ready_handshake + "
                    f"queue isolation ({g.hw_queue_isolation})."
                )
            else:
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.ready_handshake = True
                g.hypothesis = (
                    "Eliminate D2 Hyper-Q collision by isolating side stream on a dedicated "
                    "Green Context hardware engine queue."
                )
        elif cause in ("D3_DEVICE_SYNC_DEADLOCK", "D3_REARM_RACE_DEADLOCK"):
            if self.rng.random() < 0.75 or cause == "D3_REARM_RACE_DEADLOCK":
                g.sync_yield_hook = True
                g.ready_handshake = True
                if g.rearm_mode == "hw_wait_value_wakeup":
                    g.rearm_mode = "host_eager"
                g.hypothesis = (
                    "Fix D3 cudaDeviceSynchronize/cudaFree deadlock with sync_yield_hook + "
                    "ready_handshake to cleanly drain and safely re-arm side CTA."
                )
            else:
                g.idle_exit_us = self.rng.choice([150, 300, 600])
                g.rearm_mode = "host_lazy_on_signal"
                g.hypothesis = (
                    f"Fix D3 without hooks via bounded GPU idle_exit_us={g.idle_exit_us}us."
                )
        elif cause == "D4_SM_SATURATION_STARVATION":
            if g.paradigm in ("P3_cdp2_tail", "P4_cond_graph", "P5_hybrid_dormant") or self.rng.random() < 0.5:
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.ready_handshake = True
                g.hypothesis = (
                    "Fix D4 full-SM starvation by reserving complementary Green Context SMs "
                    "so side worker never competes for non-preemptive main SM slots."
                )
            else:
                g.ready_handshake = True
                g.idle_exit_us = 0
                g.side_stream_priority = "high"
                g.hypothesis = (
                    "Fix D4 launch race by guaranteeing side CTA SM residency via startup "
                    "ready_handshake before main saturates SMs."
                )
        elif cause == "D5_COOP_SM_COUNT_MISMATCH":
            g.sm_count_hook = True
            g.hypothesis = (
                "Fix D5 Green Context SM-count mismatch by hooking cudaGetDeviceProperties/"
                "cuDeviceGetAttribute to report complementary main SM count."
            )
        elif cause == "D5_COOP_SM_RESIDENCY_DEADLOCK":
            if self.rng.random() < 0.5:
                g.coop_yield_hook = True
                g.ready_handshake = True
                g.hypothesis = (
                    "Fix D5 cooperative residency deadlock by yielding side CTA on "
                    "cudaLaunchCooperativeKernel interception."
                )
            else:
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.hypothesis = (
                    "Fix D5 via complementary Green Context partitioning + SM-count hook."
                )
        elif cause == "D5_HANDWRITTEN_BARRIER_UNHOOKED":
            # Critical insight discovered when Meta-RSI injects unhooked hand-written full-SM barriers!
            if self.rng.random() < 0.75:
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.coop_yield_hook = False  # No longer needed with hard SM partition!
                g.hypothesis = (
                    "Defeat unhooked hand-written full-SM software barrier by moving to "
                    "complementary Green Context + SM-count virtualization hook."
                )
            else:
                g.idle_exit_us = self.rng.choice([150, 300])
                g.rearm_mode = "host_lazy_on_signal"
                g.hypothesis = (
                    "Attempt to survive unhooked full-SM barrier via bounded idle_exit_us SM release."
                )
        elif cause == "D6_GRAPH_STATIC_SEQ_STALL":
            g.hbm_signal_mode = "kernel_1t_gpu_atomic_seq"
            g.hypothesis = (
                "Fix D6 CUDA Graph replay stall by replacing static sequence constant with "
                "GPU-side HBM atomicAdd sequence increment."
            )
        elif cause == "D6_GRAPH_DORMANT_NO_WAKEUP":
            if self.rng.random() < 0.6:
                g.idle_exit_us = 0
                g.sync_yield_hook = True
                g.rearm_mode = "host_eager"
                g.hypothesis = (
                    "Fix D6 dormant replay deadlock by keeping side resident across Graph "
                    "replays and using sync_yield_hook for D3 safety."
                )
            else:
                g.rearm_mode = "hw_wait_value_wakeup"
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.sync_yield_hook = True
                g.hypothesis = (
                    "Fix D6 dormant wakeup with GPU-side cuStreamWaitValue64 wakeup isolated "
                    "on a dedicated Green Context queue."
                )
        else:
            g.side_threads = 1
            g.side_regs_per_thread = 16
            g.side_smem_bytes = 0
            g.hypothesis = f"Generic safety repair for root cause {cause}."

        return g

    def _op_bottleneck_perf_tune(
        self, parent: EvaluationRecord, generation: int
    ) -> ConcurrencyGenome:
        """Optimize microsecond latency, main slowdown, or L2/host overhead from Tier 2 report."""
        g = parent.genome.clone(
            name=self._next_name("tune", generation),
            operator_used="bottleneck_perf_tune",
            generation=generation,
        )
        tags = parent.perf.bottleneck_tags if parent.perf else []

        if "POLLING_L2_CONTENTION" in tags:
            g.poll_backoff_ns = self.rng.choice([100, 200, 500])
            g.side_threads = 1
            g.hypothesis = (
                f"Reduce L2/warp-scheduler contention by tuning __nanosleep={g.poll_backoff_ns}ns "
                "and shrinking side CTA to 1 thread."
            )
        elif "HIGH_P99_REACT_LATENCY" in tags or "SM_STARVATION_TAIL_SPIKE" in tags:
            if g.poll_backoff_ns > 100:
                g.poll_backoff_ns = self.rng.choice([50, 100, 200])
                g.hbm_wait_mode = "stream_wait_value64"
                g.hypothesis = (
                    f"Tighten P99 react latency via poll_backoff_ns={g.poll_backoff_ns}ns "
                    "and zero-SM cuStreamWaitValue64 wait."
                )
            else:
                g.sm_partition_mode = "green_ctx_complementary"
                g.green_ctx_side_sms = self.min_green_ctx_sms
                g.hw_queue_isolation = "green_ctx_queue"
                g.sm_count_hook = True
                g.hypothesis = (
                    "Eliminate full-SM P99 starvation spikes by isolating side worker in a "
                    "complementary Green Context."
                )
        elif "HIGH_HOST_LAUNCH_RATIO" in tags:
            g.idle_exit_us = 0
            g.rearm_mode = "host_eager"
            g.sync_yield_hook = True
            g.hypothesis = (
                "Suppress host launch ratio to ~0 by staying resident across compute windows "
                "instead of frequent idle exit/re-arm."
            )
        else:
            # Fine-grained Pareto trade-off exploration around latency vs L2/wait overhead
            choice = self.rng.choice(["backoff", "wait_mode", "threads", "cdp_epoch"])
            if choice == "backoff":
                g.poll_backoff_ns = self.rng.choice([50, 100, 200, 500])
                g.hypothesis = f"Sweep poll_backoff_ns={g.poll_backoff_ns}ns along latency/slowdown Pareto front."
            elif choice == "wait_mode":
                g.hbm_wait_mode = (
                    "stream_wait_value64" if g.hbm_wait_mode == "kernel_1t_spin" else "kernel_1t_spin"
                )
                g.hypothesis = f"Switch main wait primitive to {g.hbm_wait_mode} to trade wait latency vs queue coupling."
            elif choice == "threads":
                g.side_threads = 1
                g.side_regs_per_thread = self.rng.choice([16, 24])
                g.side_smem_bytes = 0
                g.hypothesis = "Minimize side CTA footprint to 1 thread, <=24 regs, 0 smem."
            else:
                g.cdp_epoch_us = self.rng.choice([50, 100, 250])
                g.hypothesis = f"Tune CDP2 epoch to {g.cdp_epoch_us}us to cut tail-launch boundary hits."
        return g

    def _op_cross_paradigm_crossover(
        self,
        parent_a: EvaluationRecord,
        pool: List[EvaluationRecord],
        generation: int,
    ) -> ConcurrencyGenome:
        """Splice complementary genes across two distinct MAP-Elites niches."""
        others = [r for r in pool if r.genome_id != parent_a.genome_id]
        diff_niche = [r for r in others if r.genome.niche_key() != parent_a.genome.niche_key()]
        parent_b = self.rng.choice(diff_niche or others)

        ga = parent_a.genome
        gb = parent_b.genome
        child = ga.clone(
            name=self._next_name("xover", generation),
            operator_used="cross_paradigm_crossover",
            generation=generation,
            extra_parent_id=gb.genome_id(),
        )
        # Inherit HBM protocol & backoff from B, or isolation suite from B
        if self.rng.random() < 0.5:
            child.hbm_signal_mode = gb.hbm_signal_mode
            child.hbm_wait_mode = gb.hbm_wait_mode
            child.poll_backoff_ns = gb.poll_backoff_ns
            child.side_threads = min(ga.side_threads, gb.side_threads)
            child.side_regs_per_thread = min(ga.side_regs_per_thread, gb.side_regs_per_thread)
            child.hypothesis = (
                f"Hybridize {ga.paradigm} isolation with {gb.paradigm} HBM sync & minimal resource genes."
            )
        else:
            child.sm_partition_mode = gb.sm_partition_mode
            child.green_ctx_side_sms = gb.green_ctx_side_sms
            child.sm_count_hook = gb.sm_count_hook
            child.hw_queue_isolation = gb.hw_queue_isolation
            child.sync_yield_hook = ga.sync_yield_hook or gb.sync_yield_hook
            child.ready_handshake = ga.ready_handshake or gb.ready_handshake
            child.hypothesis = (
                f"Transplant {gb.paradigm} hardware isolation ({gb.sm_partition_mode}) onto {ga.paradigm}."
            )
        return child

    def _op_paradigm_pivot(
        self,
        parent: EvaluationRecord,
        distilled_laws: List[Dict[str, Any]],
        generation: int,
    ) -> ConcurrencyGenome:
        """Pivot to another execution paradigm while preserving Meta-RSI distilled invariants."""
        target = self.rng.choice([p for p in PARADIGMS if p != parent.genome.paradigm])
        g = parent.genome.clone(
            name=self._next_name("pivot", generation),
            operator_used="paradigm_pivot",
            generation=generation,
        )
        g.paradigm = target

        # Apply distilled invariant priors automatically so pivots don't re-hit known deadlocks
        known_causes = {law.get("root_cause_tag") for law in distilled_laws}
        if "D1_STREAM0_IMPLICIT_SYNC" in known_causes:
            g.side_stream_flags = "non_blocking"
        if "D6_GRAPH_STATIC_SEQ_STALL" in known_causes:
            g.hbm_signal_mode = "kernel_1t_gpu_atomic_seq"
        if "D3_DEVICE_SYNC_DEADLOCK" in known_causes:
            g.sync_yield_hook = True
            g.ready_handshake = True

        if target == "P2_green_ctx":
            g.sm_partition_mode = "green_ctx_complementary"
            g.green_ctx_side_sms = self.min_green_ctx_sms
            g.hw_queue_isolation = "green_ctx_queue"
            g.sm_count_hook = True
            g.coop_yield_hook = False
        elif target == "P5_hybrid_dormant":
            g.idle_exit_us = self.rng.choice([300, 600, 1500])
            g.rearm_mode = self.rng.choice(["hw_wait_value_wakeup", "host_eager"])
        elif target == "P3_cdp2_tail":
            g.cdp_epoch_us = self.rng.choice([50, 100, 250])

        g.hypothesis = (
            f"Architecture pivot from {parent.genome.paradigm} to {target} carrying "
            f"{len(known_causes)} Meta-RSI deadlock invariants."
        )
        return g

    def _op_sm_and_hook_minimization(
        self, parent: EvaluationRecord, generation: int
    ) -> ConcurrencyGenome:
        """Prune redundant hooks, threads, registers, and SM footprint to push resource Pareto axis."""
        g = parent.genome.clone(
            name=self._next_name("prune", generation),
            operator_used="sm_and_hook_minimization",
            generation=generation,
        )
        pruned: List[str] = []
        if g.side_threads > 1:
            g.side_threads = 1
            pruned.append("side_threads->1")
        if g.side_regs_per_thread > 16:
            g.side_regs_per_thread = 16
            pruned.append("regs->16")
        if g.side_smem_bytes > 0:
            g.side_smem_bytes = 0
            pruned.append("smem->0")
        if g.sm_partition_mode == "green_ctx_complementary" and g.coop_yield_hook:
            g.coop_yield_hook = False
            pruned.append("drop_redundant_coop_hook")
        if g.stream0_policy == "redirect_non_blocking" and g.side_stream_flags == "non_blocking":
            g.stream0_policy = self.rng.choice(["none", "per_thread_default"])
            pruned.append(f"stream0_policy->{g.stream0_policy}")
        if g.sm_partition_mode == "green_ctx_complementary" and g.green_ctx_side_sms > self.min_green_ctx_sms:
            g.green_ctx_side_sms = self.min_green_ctx_sms
            pruned.append(f"green_ctx_side_sms->{self.min_green_ctx_sms}")
        if not pruned:
            # Test dropping stream0_policy or slightly raising backoff to cut slowdown
            g.poll_backoff_ns = self.rng.choice([100, 200, 500])
            pruned.append(f"poll_backoff_ns->{g.poll_backoff_ns}")

        g.hypothesis = f"Minimize resource & intrusiveness footprint: {', '.join(pruned)}."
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
        g.hypothesis = f"Exploratory structural mutation: {', '.join(changes)}."
        return g
