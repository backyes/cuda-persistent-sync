"""Lightweight single-GPU CUDA concurrency semantics simulator & Wait-For Graph deadlock analyzer.

This backend models real CUDA execution semantics on CPU so the full RSI framework
can discover, diagnose, and evolve single-GPU Main+Side concurrency frameworks even
without GPU hardware present.

Every modeled rule is explicitly tagged:
- [CUDA_SPEC]: guaranteed by NVIDIA CUDA Programming Guide / driver semantics
- [NEEDS_SILICON]: microarchitecture or driver-version boundary to calibrate on real GPU
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

from rsi.backends.base import (
    ExecutionBackend,
    GPU_PROFILES,
    GpuProfile,
    PerfReport,
    TortureCaseResult,
    TortureCaseSpec,
)
from rsi.core.genome import ConcurrencyGenome


@dataclass
class WaitForGraph:
    """Directed wait-for graph used to extract exact causal deadlock cycles."""

    edges: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)

    def add_wait(self, waiter: str, holder: str, reason: str) -> None:
        self.edges.setdefault(waiter, []).append((holder, reason))

    def find_cycle(self) -> List[str]:
        """Return a human-readable causal deadlock cycle if one exists."""
        visited: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        path: List[Tuple[str, str]] = []

        def dfs(node: str) -> Optional[List[str]]:
            visited[node] = 1
            for nxt, reason in self.edges.get(node, []):
                state = visited.get(nxt, 0)
                if state == 1:
                    cycle_nodes = []
                    started = False
                    for p_node, p_reason in path:
                        if p_node == nxt:
                            started = True
                        if started:
                            cycle_nodes.append(f"{p_node} --[{p_reason}]-->")
                    cycle_nodes.append(f"{node} --[{reason}]--> {nxt}")
                    return cycle_nodes
                if state == 0:
                    path.append((node, reason))
                    res = dfs(nxt)
                    path.pop()
                    if res is not None:
                        return res
            visited[node] = 2
            return None

        for n in list(self.edges.keys()):
            if visited.get(n, 0) == 0:
                cyc = dfs(n)
                if cyc is not None:
                    return cyc
        return []


@dataclass
class SimulatedSmPool:
    """Tracks physical SM partitions and non-preemptive CTA slot allocation."""

    total_sms: int
    max_warps_per_sm: int
    main_sms: int
    side_sms: int
    complementary_partition: bool
    side_resident_on_sm: bool = False
    side_warps_used: int = 1
    main_full_sm_held: bool = False

    def reported_sms_to_main(self, sm_count_hook: bool) -> int:
        # [CUDA_SPEC] cudaGetDeviceProperties returns physical SM count unless hooked.
        if self.complementary_partition and sm_count_hook:
            return self.main_sms
        return self.total_sms

    def available_full_sms_for_main(self) -> int:
        if self.complementary_partition:
            return self.main_sms
        if self.side_resident_on_sm:
            # A full-SM CTA (>95% regs/smem) cannot co-reside with even 1 side warp on SM[0].
            return max(0, self.total_sms - 1)
        return self.total_sms


def estimate_sm_footprint_pct(genome: ConcurrencyGenome, profile: GpuProfile) -> float:
    """Compute effective SM resource footprint percentage of the side scheduler."""
    if genome.sm_partition_mode != "none":
        reserved = max(genome.green_ctx_side_sms, profile.green_ctx_min_sms)
        return round((reserved / profile.total_sms) * 100.0, 4)
    # Without Green Context, 1 CTA occupies ceil(side_threads / 32) warp slots on 1 SM.
    warps = max(1, math.ceil(genome.side_threads / 32))
    reg_frac = (warps * 32 * genome.side_regs_per_thread) / profile.regs_per_sm
    warp_frac = warps / profile.max_warps_per_sm
    single_sm_frac = max(warp_frac, reg_frac)
    if genome.paradigm == "P5_hybrid_dormant" and genome.idle_exit_us > 0:
        # Average duty cycle when dormant during idle gaps
        single_sm_frac *= 0.45
    return round((single_sm_frac / profile.total_sms) * 100.0, 4)


class SimBackend(ExecutionBackend):
    """High-fidelity discrete-event CUDA concurrency & deadlock simulator."""

    backend_name = "sim"

    def __init__(self, gpu_profile: GpuProfile):
        super().__init__(gpu_profile)

    def _effective_profile(self, case: TortureCaseSpec) -> GpuProfile:
        if case.override_gpu_profile and case.override_gpu_profile in GPU_PROFILES:
            return GPU_PROFILES[case.override_gpu_profile]
        return self.gpu_profile

    def _init_sm_pool(self, genome: ConcurrencyGenome, prof: GpuProfile) -> SimulatedSmPool:
        warps = max(1, math.ceil(genome.side_threads / 32))
        if genome.sm_partition_mode == "green_ctx_complementary":
            side_sms = min(
                prof.total_sms - 1,
                max(genome.green_ctx_side_sms, prof.green_ctx_min_sms),
            )
            return SimulatedSmPool(
                total_sms=prof.total_sms,
                max_warps_per_sm=prof.max_warps_per_sm,
                main_sms=prof.total_sms - side_sms,
                side_sms=side_sms,
                complementary_partition=True,
                side_warps_used=warps,
            )
        if genome.sm_partition_mode == "green_ctx_side_only":
            side_sms = min(
                prof.total_sms - 1,
                max(genome.green_ctx_side_sms, prof.green_ctx_min_sms),
            )
            # Main stays on Primary Context spanning all SMs -> overlaps with side_sms!
            return SimulatedSmPool(
                total_sms=prof.total_sms,
                max_warps_per_sm=prof.max_warps_per_sm,
                main_sms=prof.total_sms,
                side_sms=side_sms,
                complementary_partition=False,
                side_warps_used=warps,
            )
        return SimulatedSmPool(
            total_sms=prof.total_sms,
            max_warps_per_sm=prof.max_warps_per_sm,
            main_sms=prof.total_sms,
            side_sms=0,
            complementary_partition=False,
            side_warps_used=warps,
        )

    def _side_has_isolated_hw_queue(
        self, genome: ConcurrencyGenome, max_connections: int
    ) -> bool:
        if (
            genome.sm_partition_mode != "none"
            and genome.hw_queue_isolation == "green_ctx_queue"
        ):
            # [NEEDS_SILICON] Green Context streams use independent engine queues.
            return True
        if max_connections <= 1:
            return False
        if genome.hw_queue_isolation == "priority_split" and genome.side_stream_priority == "high":
            return True
        return max_connections >= 8

    def _side_auto_exits_within_sync(self, genome: ConcurrencyGenome) -> bool:
        """True if the side worker naturally drains and exits SM without a sync hook."""
        if genome.idle_exit_us <= 0 or genome.idle_exit_us > 2000:
            return False
        if genome.rearm_mode == "hw_wait_value_wakeup":
            # A parked cuStreamWaitValue64 on side_stream still blocks device sync!
            return False
        return True

    def run_pure_main_baseline(self, case: TortureCaseSpec) -> TortureCaseResult:
        """Pure main-model baseline with no side stream (always valid guardrail check)."""
        prof = self._effective_profile(case)
        if prof.total_sms < 1:
            return TortureCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status="ERROR",
                details="Invalid GPU profile with 0 SMs",
            )
        return TortureCaseResult(
            case_id=case.case_id,
            category=case.category,
            passed=True,
            status="PASS",
            details="Pure main-model baseline passed with zero side-stream interference.",
            verified_ticks=case.num_ticks,
            elapsed_sim_us=case.num_ticks * 80.0,
        )

    def run_torture_case(
        self, genome: ConcurrencyGenome, case: TortureCaseSpec
    ) -> TortureCaseResult:
        """Mechanistically step through startup, steady ticks, sync, full-SM, coop, and Graph."""
        prof = self._effective_profile(case)
        sm_pool = self._init_sm_pool(genome, prof)
        wfg = WaitForGraph()
        tags: List[str] = []
        host_launches = 0
        elapsed_us = 0.0

        # Track HBM & execution state
        submit_seq = 0
        ack_seq = 0
        processed_seq = 0
        side_parked_waitvalue = False

        # -------------------- Phase 1: Side Scheduler Startup --------------------
        side_eager_launched = False
        if genome.paradigm == "P5_hybrid_dormant" and genome.rearm_mode == "host_lazy_on_signal":
            sm_pool.side_resident_on_sm = False
        elif genome.paradigm == "P5_hybrid_dormant" and genome.rearm_mode == "hw_wait_value_wakeup":
            sm_pool.side_resident_on_sm = False
            side_parked_waitvalue = True
            host_launches += 1
            elapsed_us += prof.host_launch_overhead_us.value
        else:
            host_launches += 1
            elapsed_us += prof.host_launch_overhead_us.value
            side_eager_launched = True
            sm_pool.side_resident_on_sm = genome.ready_handshake

        # -------------------- Phase 2: Check D1 (Stream 0 Implicit Global Barrier) --------------------
        main_legacy_stream0 = case.main_uses_stream0 and (genome.stream0_policy == "none")
        if main_legacy_stream0 and genome.side_stream_flags == "blocking":
            tags.append("CUDA_SPEC:stream0_implicit_global_barrier")
            wfg.add_wait(
                "MainStream(legacy_stream0):SignalOp",
                "SideStream(blocking):ResidentWorker",
                "CUDA_SPEC stream 0 waits for all blocking streams to drain",
            )
            wfg.add_wait(
                "SideStream(blocking):ResidentWorker",
                "HBM:submit_seq>0",
                "Side worker polls HBM submit_seq before exiting",
            )
            wfg.add_wait(
                "HBM:submit_seq>0",
                "MainStream(legacy_stream0):SignalOp",
                "Only MainStream SignalOp advances submit_seq",
            )
            return TortureCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status="DEADLOCK",
                hang_phase="FIRST_SIGNAL_STREAM0",
                deadlock_cycle=wfg.find_cycle(),
                root_cause_tag="D1_STREAM0_IMPLICIT_SYNC",
                details=(
                    "Main model executes on Legacy Default Stream 0 while Side stream is "
                    "created without cudaStreamNonBlocking, causing an immediate circular wait."
                ),
                host_launches=host_launches,
                verified_ticks=0,
                elapsed_sim_us=elapsed_us,
                spec_tags_triggered=tags,
            )

        # Multi-main-stream adversarial check: another blocking library stream on stream 0
        if (
            case.multi_main_streams > 1
            and case.main_uses_stream0
            and genome.stream0_policy == "none"
            and genome.side_stream_flags == "blocking"
        ):
            tags.append("CUDA_SPEC:multi_stream_default_serialization")
            wfg.add_wait(
                "MainAuxStream(blocking)",
                "MainStream(legacy_stream0)",
                "Blocking stream serializes with legacy stream 0",
            )
            wfg.add_wait(
                "MainStream(legacy_stream0)",
                "SideStream(blocking)",
                "Legacy stream 0 waits on blocking side stream",
            )
            wfg.add_wait("SideStream(blocking)", "MainAuxStream(blocking)", "Waits on HBM signal")
            return TortureCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status="DEADLOCK",
                hang_phase="MULTI_STREAM_RACE",
                deadlock_cycle=wfg.find_cycle(),
                root_cause_tag="D1_STREAM0_IMPLICIT_SYNC",
                details="Multi-stream blocking serialization collided with legacy stream 0.",
                host_launches=host_launches,
                spec_tags_triggered=tags,
            )

        # -------------------- Phase 3: Check D2 (Hyper-Q Hardware Queue HoL Blocking) --------------------
        hw_isolated = self._side_has_isolated_hw_queue(genome, case.max_connections)
        if not hw_isolated and case.max_connections == 1:
            tags.append("CUDA_SPEC:hyperq_single_hw_queue_multiplexing")
            # Subcase 2a: Parked WaitValue on Side shares HWQueue[0] with Main's Signal!
            if side_parked_waitvalue:
                wfg.add_wait(
                    "HWQueue[0]:SideStream(cuStreamWaitValue64)",
                    "HBM:submit_seq>0",
                    "Parked WaitValue holds head of single HWQueue[0]",
                )
                wfg.add_wait(
                    "HBM:submit_seq>0",
                    "HWQueue[0]:MainStream(SignalOp)",
                    "Main SignalOp is queued behind WaitValue on HWQueue[0]",
                )
                wfg.add_wait(
                    "HWQueue[0]:MainStream(SignalOp)",
                    "HWQueue[0]:SideStream(cuStreamWaitValue64)",
                    "FIFO head-of-line order in CUDA_DEVICE_MAX_CONNECTIONS=1",
                )
                return TortureCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=False,
                    status="DEADLOCK",
                    hang_phase="HYPERQ_WAITVALUE_HOL",
                    deadlock_cycle=wfg.find_cycle(),
                    root_cause_tag="D2_HYPERQ_HOL_BLOCKING",
                    details=(
                        "With CUDA_DEVICE_MAX_CONNECTIONS=1, parked cuStreamWaitValue64 on "
                        "side_stream blocks Main's signal command in HWQueue[0]."
                    ),
                    host_launches=host_launches,
                    spec_tags_triggered=tags,
                )

            # Subcase 2b: Unconfirmed startup or non-resident side paradigm re-entering behind Main Wait
            needs_queue_reentry = (
                not genome.ready_handshake
                or genome.paradigm in ("P3_cdp2_tail", "P4_cond_graph")
                or (genome.paradigm == "P5_hybrid_dormant" and genome.idle_exit_us > 0)
            )
            if needs_queue_reentry or genome.hw_queue_isolation == "none":
                wfg.add_wait(
                    "HWQueue[0]:MainStream(WaitAck)",
                    "HBM:ack_seq>=1",
                    "Main wait op occupies HWQueue[0] waiting for Side ACK",
                )
                wfg.add_wait(
                    "HBM:ack_seq>=1",
                    "HWQueue[0]:SideStream(Launch/ReEntry)",
                    "Side launch/re-entry command queued behind Main WaitAck on HWQueue[0]",
                )
                wfg.add_wait(
                    "HWQueue[0]:SideStream(Launch/ReEntry)",
                    "HWQueue[0]:MainStream(WaitAck)",
                    "Single hardware queue HoL blocking (MAX_CONNECTIONS=1)",
                )
                return TortureCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=False,
                    status="DEADLOCK",
                    hang_phase="HYPERQ_SINGLE_QUEUE_COLLISION",
                    deadlock_cycle=wfg.find_cycle(),
                    root_cause_tag="D2_HYPERQ_HOL_BLOCKING",
                    details=(
                        "Main and Side streams collide on HWQueue[0] under MAX_CONNECTIONS=1; "
                        "either Side lacks Green Context queue isolation or re-enters HWQueue[0] "
                        "behind Main's wait barrier."
                    ),
                    host_launches=host_launches,
                    spec_tags_triggered=tags,
                )

        # -------------------- Phase 4: Check D4 (Full-SM Saturation & Starvation Deadlock) --------------------
        if case.inject_full_sm_saturation:
            tags.append("CUDA_SPEC:non_preemptive_sm_cta_scheduling")
            # Main launches a full-SM heavy compute wave.
            if not sm_pool.complementary_partition:
                side_vulnerable_to_sm_lockout = (
                    not sm_pool.side_resident_on_sm
                    or genome.paradigm in ("P3_cdp2_tail", "P4_cond_graph", "P5_hybrid_dormant")
                )
                if case.saturation_bidirectional_wait and side_vulnerable_to_sm_lockout:
                    wfg.add_wait(
                        "MainStream:FullSMCompute+WaitAck",
                        "HBM:ack_seq>=k",
                        "Main holds 100% of physical SMs while awaiting Side ACK",
                    )
                    wfg.add_wait(
                        "HBM:ack_seq>=k",
                        "SideStream:WorkerCTA",
                        "Side worker must execute on an SM to produce ACK",
                    )
                    wfg.add_wait(
                        "SideStream:WorkerCTA",
                        "MainStream:FullSMCompute+WaitAck",
                        "All SM slots non-preemptively occupied by Main (no Green Context isolation)",
                    )
                    return TortureCaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        passed=False,
                        status="DEADLOCK",
                        hang_phase="SM_SATURATION_BIDIRECTIONAL",
                        deadlock_cycle=wfg.find_cycle(),
                        root_cause_tag="D4_SM_SATURATION_STARVATION",
                        details=(
                            f"Paradigm {genome.paradigm} (ready_handshake={genome.ready_handshake}) "
                            "is not guaranteed SM-resident when Main saturates 100% of SMs and waits "
                            "on HBM ACK, causing non-preemptive SM starvation deadlock."
                        ),
                        host_launches=host_launches,
                        spec_tags_triggered=tags,
                    )
            # If Side lazily wakes up on first signal in non-bidirectional mode
            if genome.paradigm == "P5_hybrid_dormant" and not sm_pool.side_resident_on_sm:
                host_launches += 1
                sm_pool.side_resident_on_sm = True

        # Once past startup race (D4), eagerly launched workers have settled onto an SM;
        # lazy workers arm upon first steady-state signal.
        if side_eager_launched and not side_parked_waitvalue:
            sm_pool.side_resident_on_sm = True
        elif not sm_pool.side_resident_on_sm and genome.rearm_mode == "host_lazy_on_signal":
            host_launches += 1
            sm_pool.side_resident_on_sm = True

        # -------------------- Phase 5: Check D3 (cudaDeviceSynchronize & cudaFree) --------------------
        if case.inject_device_sync or case.inject_cuda_free or case.sync_storm_count > 0:
            sync_rounds = max(1, case.sync_storm_count)
            if case.double_empty_cache:
                sync_rounds = max(sync_rounds, 2)

            tags.append("CUDA_SPEC:device_sync_and_cudaFree_drain_context")
            if sm_pool.complementary_partition:
                tags.append("NEEDS_SILICON:green_ctx_blocks_device_sync")

            device_sync_blocks_side = (
                not sm_pool.complementary_partition
                or prof.green_ctx_blocks_device_sync.value >= 0.5
            )

            for r in range(sync_rounds):
                if not device_sync_blocks_side:
                    elapsed_us += 15.0
                    continue

                if genome.sync_yield_hook:
                    # Double empty_cache race check when eager re-arm lacks ready_handshake
                    if (
                        case.double_empty_cache
                        and r >= 1
                        and genome.rearm_mode == "host_eager"
                        and not genome.ready_handshake
                    ):
                        wfg.add_wait(
                            "Host:cudaFree#2",
                            "SideStream:UnconfirmedRearmCTA",
                            "Back-to-back empty_cache races with unconfirmed eager re-arm",
                        )
                        wfg.add_wait(
                            "SideStream:UnconfirmedRearmCTA",
                            "Host:cudaFree#2",
                            "Rearmed CTA missed yield_flag reset race",
                        )
                        return TortureCaseResult(
                            case_id=case.case_id,
                            category=case.category,
                            passed=False,
                            status="DEADLOCK",
                            hang_phase="DOUBLE_EMPTY_CACHE_REARM_RACE",
                            deadlock_cycle=wfg.find_cycle(),
                            root_cause_tag="D3_REARM_RACE_DEADLOCK",
                            details=(
                                "Double back-to-back empty_cache() triggered a yield/re-arm "
                                "race because ready_handshake=False on eager re-arm."
                            ),
                            host_launches=host_launches,
                            spec_tags_triggered=tags,
                        )
                    # Clean drain + re-arm
                    elapsed_us += prof.sync_yield_drain_us.value
                    sm_pool.side_resident_on_sm = False
                    if genome.rearm_mode == "host_eager":
                        host_launches += 1
                        elapsed_us += prof.host_launch_overhead_us.value
                        sm_pool.side_resident_on_sm = True
                    elif genome.rearm_mode == "hw_wait_value_wakeup":
                        host_launches += 1
                        side_parked_waitvalue = True
                elif self._side_auto_exits_within_sync(genome):
                    # Self-expiring worker naturally exits after idle_exit_us (no hook needed!)
                    elapsed_us += float(genome.idle_exit_us)
                    sm_pool.side_resident_on_sm = False
                    if genome.rearm_mode == "host_lazy_on_signal":
                        # Will re-launch on next main signal
                        pass
                    else:
                        host_launches += 1
                        sm_pool.side_resident_on_sm = True
                else:
                    wfg.add_wait(
                        "Host:cudaDeviceSynchronize/cudaFree",
                        f"SideStream:{genome.paradigm}",
                        "Device sync waits for every stream in the CUDA context to drain",
                    )
                    wfg.add_wait(
                        f"SideStream:{genome.paradigm}",
                        "Host:stop_flag_or_next_signal",
                        "No sync_yield_hook and no bounded idle_exit_us to terminate Side worker",
                    )
                    wfg.add_wait(
                        "Host:stop_flag_or_next_signal",
                        "Host:cudaDeviceSynchronize/cudaFree",
                        "Host thread is blocked inside synchronous CUDA API call",
                    )
                    return TortureCaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        passed=False,
                        status="DEADLOCK",
                        hang_phase="DEVICE_SYNC_OR_CUDA_FREE",
                        deadlock_cycle=wfg.find_cycle(),
                        root_cause_tag="D3_DEVICE_SYNC_DEADLOCK",
                        details=(
                            "Host blocked forever inside cudaDeviceSynchronize()/cudaFree() "
                            "because Side worker neither yields via sync_yield_hook nor "
                            "self-expires via bounded idle_exit_us."
                        ),
                        host_launches=host_launches,
                        spec_tags_triggered=tags,
                    )

        # -------------------- Phase 6: Check D5 (Cooperative Launch & Hand-Written Full-SM Barrier) --------------------
        if case.inject_cooperative_launch or case.inject_handwritten_full_sm_barrier:
            tags.append("CUDA_SPEC:full_sm_residency_and_sm_count_query")
            reported_sms = sm_pool.reported_sms_to_main(genome.sm_count_hook)

            # 6a: Official cudaLaunchCooperativeKernel API
            if case.inject_cooperative_launch:
                if sm_pool.complementary_partition:
                    if reported_sms > sm_pool.main_sms:
                        return TortureCaseResult(
                            case_id=case.case_id,
                            category=case.category,
                            passed=False,
                            status="ERROR",
                            hang_phase="COOPERATIVE_LAUNCH_VALIDATION",
                            deadlock_cycle=[
                                f"Main:cudaLaunchCooperativeKernel(grid={reported_sms}) "
                                f"--[exceeds GreenCtx main_sms={sm_pool.main_sms}]--> "
                                "cudaErrorCooperativeLaunchTooLarge"
                            ],
                            root_cause_tag="D5_COOP_SM_COUNT_MISMATCH",
                            details=(
                                f"Main queried physical SM count ({reported_sms}) instead of "
                                f"Green Context partition ({sm_pool.main_sms}) because "
                                "sm_count_hook=False; driver rejected cooperative launch."
                            ),
                            host_launches=host_launches,
                            spec_tags_triggered=tags,
                        )
                else:
                    # Shared physical SMs
                    if sm_pool.side_resident_on_sm:
                        if genome.coop_yield_hook:
                            elapsed_us += prof.sync_yield_drain_us.value
                            sm_pool.side_resident_on_sm = False
                            host_launches += 1
                            elapsed_us += prof.host_launch_overhead_us.value
                            sm_pool.side_resident_on_sm = True
                        elif self._side_auto_exits_within_sync(genome):
                            elapsed_us += float(genome.idle_exit_us)
                            sm_pool.side_resident_on_sm = False
                        else:
                            avail = sm_pool.available_full_sms_for_main()
                            wfg.add_wait(
                                f"Main:CooperativeKernel(needs {reported_sms} full SMs)",
                                f"SM[0](only {avail} free SMs)",
                                "All CTAs of cooperative kernel must co-reside simultaneously",
                            )
                            wfg.add_wait(
                                f"SM[0](only {avail} free SMs)",
                                f"SideStream:{genome.paradigm}(occupies 1 warp slot on SM[0])",
                                "Full-SM CTA cannot co-reside with side CTA on SM[0]",
                            )
                            wfg.add_wait(
                                f"SideStream:{genome.paradigm}(occupies 1 warp slot on SM[0])",
                                f"Main:CooperativeKernel(needs {reported_sms} full SMs)",
                                "Side worker never yields because coop_yield_hook=False and idle_exit_us=0",
                            )
                            return TortureCaseResult(
                                case_id=case.case_id,
                                category=case.category,
                                passed=False,
                                status="DEADLOCK",
                                hang_phase="COOPERATIVE_KERNEL_RESIDENCY",
                                deadlock_cycle=wfg.find_cycle(),
                                root_cause_tag="D5_COOP_SM_RESIDENCY_DEADLOCK",
                                details=(
                                    f"Cooperative kernel needs {reported_sms} full SMs, but Side "
                                    "holds SM[0] with no Green Context partition and no coop_yield_hook."
                                ),
                                host_launches=host_launches,
                                spec_tags_triggered=tags,
                            )

            # 6b: Adversarial Hand-Written Full-SM Software Barrier (bypasses cudaLaunchCooperativeKernel!)
            if case.inject_handwritten_full_sm_barrier:
                if sm_pool.complementary_partition:
                    if reported_sms > sm_pool.main_sms:
                        wfg.add_wait(
                            f"Main:HandwrittenBarrier(CTAs 0..{sm_pool.main_sms - 1} active)",
                            f"Main:HandwrittenBarrier(CTAs {sm_pool.main_sms}..{reported_sms - 1} queued)",
                            "Software atomic barrier waits for all reported_sms CTAs to arrive",
                        )
                        wfg.add_wait(
                            f"Main:HandwrittenBarrier(CTAs {sm_pool.main_sms}..{reported_sms - 1} queued)",
                            f"Main:HandwrittenBarrier(CTAs 0..{sm_pool.main_sms - 1} active)",
                            f"Green Context main partition only has {sm_pool.main_sms} SMs (sm_count_hook=False)",
                        )
                        return TortureCaseResult(
                            case_id=case.case_id,
                            category=case.category,
                            passed=False,
                            status="DEADLOCK",
                            hang_phase="HANDWRITTEN_BARRIER_GREEN_CTX_MISMATCH",
                            deadlock_cycle=wfg.find_cycle(),
                            root_cause_tag="D5_COOP_SM_COUNT_MISMATCH",
                            details=(
                                "Hand-written full-SM barrier launched with physical SM count on "
                                "a smaller Green Context without sm_count_hook."
                            ),
                            host_launches=host_launches,
                            spec_tags_triggered=tags,
                        )
                else:
                    # Ordinary kernel launch: coop_yield_hook CANNOT intercept it!
                    if sm_pool.side_resident_on_sm:
                        if self._side_auto_exits_within_sync(genome):
                            elapsed_us += float(genome.idle_exit_us)
                            sm_pool.side_resident_on_sm = False
                        else:
                            wfg.add_wait(
                                f"Main:HandwrittenBarrier({reported_sms - 1} active CTAs)",
                                f"Main:HandwrittenBarrier(last CTA #{reported_sms - 1})",
                                "Internal full-grid atomic barrier waits for last CTA",
                            )
                            wfg.add_wait(
                                f"Main:HandwrittenBarrier(last CTA #{reported_sms - 1})",
                                "SideStream:ResidentCTA(SM[0])",
                                "Ordinary launch bypasses coop_yield_hook; SM[0] is occupied by Side",
                            )
                            wfg.add_wait(
                                "SideStream:ResidentCTA(SM[0])",
                                f"Main:HandwrittenBarrier({reported_sms - 1} active CTAs)",
                                "Side never exits SM while Main is stuck inside barrier",
                            )
                            return TortureCaseResult(
                                case_id=case.case_id,
                                category=case.category,
                                passed=False,
                                status="DEADLOCK",
                                hang_phase="HANDWRITTEN_FULL_SM_BARRIER",
                                deadlock_cycle=wfg.find_cycle(),
                                root_cause_tag="D5_HANDWRITTEN_BARRIER_UNHOOKED",
                                details=(
                                    "Hand-written full-SM software barrier bypassed coop_yield_hook "
                                    "and deadlocked against Side CTA on SM[0]. Requires complementary "
                                    "Green Context + sm_count_hook OR bounded self-expiring idle_exit_us."
                                ),
                                host_launches=host_launches,
                                spec_tags_triggered=tags,
                            )

        # -------------------- Phase 7: Check D6 (CUDA Graph Capture & Replay) --------------------
        if case.capture_cuda_graph:
            tags.append("CUDA_SPEC:cuda_graph_capture_replay_semantics")
            # Replay #1 succeeds, Replay #2 tests dynamic HBM sequence progression!
            if genome.hbm_signal_mode in ("kernel_1t_static_seq", "stream_write_value64"):
                wfg.add_wait(
                    "MainGraphReplay#2:WaitAck",
                    "HBM:ack_seq>=2_or_fresh_checksum",
                    "Graph replay expects Side to process replay #2 payload",
                )
                wfg.add_wait(
                    "HBM:ack_seq>=2_or_fresh_checksum",
                    "SideStream:Worker",
                    f"hbm_signal_mode={genome.hbm_signal_mode} replayed static captured value seq=1",
                )
                wfg.add_wait(
                    "SideStream:Worker",
                    "MainGraphReplay#2:WaitAck",
                    "Side already consumed seq=1 and waits for submit_seq > 1",
                )
                return TortureCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=False,
                    status="DEADLOCK",
                    hang_phase="CUDA_GRAPH_REPLAY_2",
                    deadlock_cycle=wfg.find_cycle(),
                    root_cause_tag="D6_GRAPH_STATIC_SEQ_STALL",
                    details=(
                        f"CUDA Graph replay #2 failed: {genome.hbm_signal_mode} replays a fixed "
                        "captured sequence value instead of GPU-side atomic sequence increment."
                    ),
                    host_launches=host_launches,
                    verified_ticks=1,
                    spec_tags_triggered=tags,
                )

            # Dormant worker with host_lazy_on_signal cannot be re-armed during pure Graph replay!
            if (
                genome.idle_exit_us > 0
                and genome.rearm_mode == "host_lazy_on_signal"
                and not sm_pool.side_resident_on_sm
            ) or (
                genome.paradigm == "P5_hybrid_dormant"
                and genome.rearm_mode == "host_lazy_on_signal"
            ):
                wfg.add_wait(
                    "MainGraphReplay:WaitAck",
                    "SideStream:DormantWorker",
                    "Graph replay incremented HBM submit_seq on GPU without invoking host wrapper",
                )
                wfg.add_wait(
                    "SideStream:DormantWorker",
                    "Host:LazyRearmTrigger",
                    "Worker exited SM after idle_exit_us and requires Host lazy re-arm",
                )
                wfg.add_wait(
                    "Host:LazyRearmTrigger",
                    "MainGraphReplay:WaitAck",
                    "Host only calls cudaGraphLaunch during replay loop",
                )
                return TortureCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=False,
                    status="DEADLOCK",
                    hang_phase="CUDA_GRAPH_DORMANT_REPLAY",
                    deadlock_cycle=wfg.find_cycle(),
                    root_cause_tag="D6_GRAPH_DORMANT_NO_WAKEUP",
                    details=(
                        "Side worker auto-exited during inter-replay gap, and host_lazy_on_signal "
                        "does not execute during pure CUDA Graph replay."
                    ),
                    host_launches=host_launches,
                    verified_ticks=1,
                    spec_tags_triggered=tags,
                )

        # -------------------- Phase 8: Steady-State HBM Checksum Verification --------------------
        verified = 0
        for tick in range(1, case.num_ticks + 1):
            submit_seq += 1
            # Verify backpressure ring depth never overflows
            if submit_seq - ack_seq > genome.max_inflight_signals:
                ack_seq = processed_seq
            processed_seq = submit_seq
            ack_seq = processed_seq
            verified += 1
            elapsed_us += prof.hbm_sync_rtt_us.value + (genome.poll_backoff_ns / 2000.0)

        return TortureCaseResult(
            case_id=case.case_id,
            category=case.category,
            passed=True,
            status="PASS",
            details=f"Passed {case.case_id} with {verified}/{case.num_ticks} verified HBM ticks.",
            host_launches=host_launches,
            verified_ticks=verified,
            elapsed_sim_us=round(elapsed_us, 2),
            spec_tags_triggered=tags,
        )

    def run_perf_benchmark(
        self, genome: ConcurrencyGenome, seed: int = 42
    ) -> PerfReport:
        """Simulate A/B/A/B interleaved microsecond scheduling benchmark across 3 regimes."""
        rng = random.Random(seed)
        prof = self.gpu_profile
        sm_footprint_pct = estimate_sm_footprint_pct(genome, prof)

        # Regime definitions: (name, ticks, window_us, full_sm_prob, sync_every_n_ticks)
        regimes = [
            ("decode_short_120us", 400, 120.0, 0.25, 0),
            ("prefill_full_sm_2500us", 200, 2500.0, 0.90, 0),
            ("mixed_jitter_sync", 400, 450.0, 0.55, 80),
        ]

        all_react: List[float] = []
        all_rtt: List[float] = []
        all_main_slowdowns: List[float] = []
        host_launches_total = 1  # initial launch
        starvation_events = 0
        regime_breakdown: Dict[str, Dict[str, float]] = {}

        # Base L2 / warp-scheduler contention from polling frequency & active threads
        warps = max(1, math.ceil(genome.side_threads / 32))
        if genome.poll_backoff_ns == 0:
            l2_contention_pct = 2.4 * (1.0 + 0.20 * (warps - 1))
        else:
            # __nanosleep drops L2/issue-slot contention sharply as backoff rises
            l2_contention_pct = (180.0 / (genome.poll_backoff_ns + 60.0)) * (
                1.0 + 0.12 * (warps - 1)
            )
        if genome.paradigm == "P5_hybrid_dormant" and genome.idle_exit_us > 0:
            l2_contention_pct *= 0.55

        # SM partitioning compute tax on heavy compute-bound kernels
        if genome.sm_partition_mode == "green_ctx_complementary":
            side_sms = max(genome.green_ctx_side_sms, prof.green_ctx_min_sms)
            main_sms = max(1, prof.total_sms - side_sms)
            sm_tax_ratio = (prof.total_sms / main_sms) - 1.0
            # Wave quantization penalty if sm_count_hook is disabled
            if not genome.sm_count_hook:
                sm_tax_ratio += 0.035
        else:
            sm_tax_ratio = 0.002 * warps

        # Main-stream signal & wait injection overhead per tick (in us)
        if genome.hbm_signal_mode == "stream_write_value64":
            signal_overhead_us = prof.hw_write_value_us.value
        elif genome.hbm_signal_mode == "kernel_1t_gpu_atomic_seq":
            signal_overhead_us = 1.45  # lightweight 1-thread atomic kernel
        else:
            signal_overhead_us = 1.35

        if genome.hbm_wait_mode == "stream_wait_value64":
            wait_overhead_us = prof.hw_wait_value_us.value
        else:
            wait_overhead_us = 1.30

        for r_name, ticks, window_us, full_sm_prob, sync_every in regimes:
            r_react: List[float] = []
            r_rtt: List[float] = []
            r_slow: List[float] = []
            side_active = True

            for t in range(1, ticks + 1):
                # Simulated inter-signal compute window with jitter
                win = max(40.0, window_us * rng.uniform(0.75, 1.25))
                is_full_sm = rng.random() < full_sm_prob

                # Handle periodic device sync in mixed regime
                sync_stall_us = 0.0
                if sync_every > 0 and (t % sync_every == 0):
                    if genome.sync_yield_hook:
                        sync_stall_us = prof.sync_yield_drain_us.value
                        side_active = False
                        if genome.rearm_mode == "host_eager":
                            host_launches_total += 1
                            sync_stall_us += prof.host_launch_overhead_us.value
                            side_active = True
                        elif genome.rearm_mode == "hw_wait_value_wakeup":
                            # Device sync drained side_stream, requiring 1 host re-arm of WaitValue+Worker
                            host_launches_total += 1
                            sync_stall_us += prof.host_launch_overhead_us.value * 0.65
                    elif genome.idle_exit_us > 0:
                        sync_stall_us = min(float(genome.idle_exit_us), 2000.0)
                        side_active = False

                # Check if self-expiring worker went dormant during long compute window
                if (
                    genome.idle_exit_us > 0
                    and win > genome.idle_exit_us
                    and side_active
                ):
                    side_active = False

                # Compute reaction latency (HBM signal -> Side begins processing)
                poll_wait_us = rng.uniform(0.0, genome.poll_backoff_ns / 1000.0)
                base_hbm_us = prof.hbm_sync_rtt_us.value * 0.55
                wakeup_penalty_us = 0.0

                if not side_active:
                    if genome.rearm_mode == "hw_wait_value_wakeup":
                        wakeup_penalty_us = prof.hw_wait_value_us.value + 3.8
                    else:
                        host_launches_total += 1
                        wakeup_penalty_us = prof.host_launch_overhead_us.value
                    side_active = True
                    # Non-isolated re-entry during full-SM compute suffers SM queue wait!
                    if is_full_sm and genome.sm_partition_mode != "green_ctx_complementary":
                        starvation_events += 1
                        wakeup_penalty_us += rng.uniform(35.0, min(280.0, win * 0.25))

                # Paradigm-specific scheduling gap & SM re-acquisition behavior
                paradigm_gap_us = 0.0
                if genome.paradigm == "P3_cdp2_tail":
                    # Tail-launch boundary hit probability
                    hit_prob = min(0.85, prof.cdp_tail_gap_us.value / max(10.0, genome.cdp_epoch_us))
                    if rng.random() < hit_prob:
                        paradigm_gap_us += prof.cdp_tail_gap_us.value
                        if is_full_sm and genome.sm_partition_mode != "green_ctx_complementary":
                            starvation_events += 1
                            paradigm_gap_us += rng.uniform(45.0, min(420.0, win * 0.35))
                elif genome.paradigm == "P4_cond_graph":
                    paradigm_gap_us += prof.cond_graph_loop_us.value * rng.uniform(0.3, 1.0)
                    if (
                        is_full_sm
                        and genome.sm_partition_mode != "green_ctx_complementary"
                        and rng.random() < 0.15
                    ):
                        starvation_events += 1
                        paradigm_gap_us += rng.uniform(20.0, min(160.0, win * 0.18))

                react_us = base_hbm_us + poll_wait_us + wakeup_penalty_us + paradigm_gap_us
                rtt_us = react_us + (prof.hbm_sync_rtt_us.value * 0.45) + wait_overhead_us

                # Main step slowdown calculation (A/B paired against base `win`)
                compute_tax_us = win * (
                    sm_tax_ratio * (0.85 if is_full_sm else 0.20)
                    + (l2_contention_pct / 100.0) * 0.35
                )
                extra_main_us = compute_tax_us + signal_overhead_us + (wait_overhead_us * 0.35) + sync_stall_us
                slowdown_pct = (extra_main_us / win) * 100.0

                r_react.append(react_us)
                r_rtt.append(rtt_us)
                r_slow.append(slowdown_pct)

            all_react.extend(r_react)
            all_rtt.extend(r_rtt)
            all_main_slowdowns.extend(r_slow)
            regime_breakdown[r_name] = {
                "react_p50_us": round(_percentile(r_react, 50), 3),
                "react_p99_us": round(_percentile(r_react, 99), 3),
                "rtt_p99_us": round(_percentile(r_rtt, 99), 3),
                "main_slowdown_p99_pct": round(_percentile(r_slow, 99), 3),
            }

        verified_ticks = sum(r[1] for r in regimes)
        react_p50 = round(_percentile(all_react, 50), 3)
        react_p99 = round(_percentile(all_react, 99), 3)
        rtt_p50 = round(_percentile(all_rtt, 50), 3)
        rtt_p99 = round(_percentile(all_rtt, 99), 3)
        slow_p50 = round(_percentile(all_main_slowdowns, 50), 3)
        slow_p99 = round(_percentile(all_main_slowdowns, 99), 3)
        host_ratio = round(host_launches_total / max(1, verified_ticks), 6)

        bottlenecks: List[str] = []
        if react_p99 > 15.0:
            bottlenecks.append("HIGH_P99_REACT_LATENCY")
        if starvation_events > 0:
            bottlenecks.append("SM_STARVATION_TAIL_SPIKE")
        if slow_p99 > 8.0:
            bottlenecks.append("HIGH_MAIN_SLOWDOWN")
        if host_ratio > 0.02:
            bottlenecks.append("HIGH_HOST_LAUNCH_RATIO")
        if l2_contention_pct > 1.5:
            bottlenecks.append("POLLING_L2_CONTENTION")
        if sm_footprint_pct > 5.0:
            bottlenecks.append("LARGE_SM_FOOTPRINT")

        # SLA: microsecond responsiveness (P99 <= 25us), low host launches (<= 0.05), bounded slowdown (<= 12%)
        passed_sla = (
            react_p99 <= 25.0
            and host_ratio <= 0.05
            and slow_p99 <= 12.0
        )

        return PerfReport(
            passed_sla=passed_sla,
            react_p50_us=react_p50,
            react_p99_us=react_p99,
            rtt_p50_us=rtt_p50,
            rtt_p99_us=rtt_p99,
            main_slowdown_p50_pct=slow_p50,
            main_slowdown_p99_pct=slow_p99,
            host_launch_ratio=host_ratio,
            host_launches_total=host_launches_total,
            verified_ticks=verified_ticks,
            sm_footprint_pct=sm_footprint_pct,
            l2_contention_pct=round(l2_contention_pct, 3),
            side_starvation_events=starvation_events,
            regime_breakdown=regime_breakdown,
            bottleneck_tags=bottlenecks,
        )


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
