"""Genome schema representing single-GPU Main + Side concurrency frameworks.

A ConcurrencyGenome encodes an executable architectural blueprint spanning:
- Side-stream execution paradigm (P1..P5)
- Minimal resource footprint (down to 1 thread / 1 CTA, low registers, 0 smem)
- Stream & Hyper-Q queue isolation policies
- Deadlock mitigation hooks (Stream 0 redirect, Sync/Free yield, Coop yield, SM count hook)
- HBM synchronization & wakeup protocols (including CUDA Graph GPU-atomic sequences)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Dict, List, Tuple


PARADIGMS: Tuple[str, ...] = (
    "P1_persistent_hook",
    "P2_green_ctx",
    "P3_cdp2_tail",
    "P4_cond_graph",
    "P5_hybrid_dormant",
)

GENE_SPACE: Dict[str, List[Any]] = {
    "paradigm": list(PARADIGMS),
    "side_threads": [1, 32, 64, 128, 256],
    "side_regs_per_thread": [16, 24, 32, 48],
    "side_smem_bytes": [0, 64, 256],
    "side_stream_flags": ["blocking", "non_blocking"],
    "side_stream_priority": ["default", "high"],
    "stream0_policy": ["none", "per_thread_default", "redirect_non_blocking"],
    "hw_queue_isolation": ["none", "priority_split", "green_ctx_queue"],
    "sync_yield_hook": [False, True],
    "coop_yield_hook": [False, True],
    "sm_partition_mode": ["none", "green_ctx_side_only", "green_ctx_complementary"],
    "green_ctx_side_sms": [0, 2, 4, 8],
    "sm_count_hook": [False, True],
    "hbm_signal_mode": [
        "kernel_1t_static_seq",
        "kernel_1t_gpu_atomic_seq",
        "stream_write_value64",
    ],
    "hbm_wait_mode": ["kernel_1t_spin", "stream_wait_value64"],
    "poll_backoff_ns": [0, 50, 100, 200, 500, 1000, 2000],
    "idle_exit_us": [0, 150, 300, 600, 1500, 5000],
    "cdp_epoch_us": [20, 50, 100, 250],
    "ready_handshake": [False, True],
    "rearm_mode": ["host_eager", "host_lazy_on_signal", "hw_wait_value_wakeup"],
    "max_inflight_signals": [4, 16, 32, 64],
}


@dataclass
class ConcurrencyGenome:
    """Declarative architecture specification of a single-GPU concurrency framework."""

    name: str = "unnamed"
    paradigm: str = "P1_persistent_hook"

    # Minimal side-stream kernel footprint (minimum 1 thread)
    side_threads: int = 1
    side_regs_per_thread: int = 24
    side_smem_bytes: int = 0

    # Stream & hardware work-queue isolation
    side_stream_flags: str = "non_blocking"
    side_stream_priority: str = "high"
    stream0_policy: str = "none"
    hw_queue_isolation: str = "priority_split"

    # Runtime / Driver API interception hooks (no MPS, zero model code edits)
    sync_yield_hook: bool = False
    coop_yield_hook: bool = False
    sm_count_hook: bool = False

    # CUDA 12.4+ Green Contexts SM partitioning
    sm_partition_mode: str = "none"
    green_ctx_side_sms: int = 0

    # HBM synchronization protocol between Main stream and Side stream
    hbm_signal_mode: str = "kernel_1t_static_seq"
    hbm_wait_mode: str = "kernel_1t_spin"
    poll_backoff_ns: int = 1000

    # Lifecycle & self-scheduling parameters
    idle_exit_us: int = 0
    cdp_epoch_us: int = 50
    ready_handshake: bool = False
    rearm_mode: str = "host_eager"
    max_inflight_signals: int = 32

    # Lineage metadata for RSI provenance
    parent_ids: List[str] = field(default_factory=list)
    operator_used: str = "seed"
    hypothesis: str = ""
    generation: int = 0

    def structural_dict(self) -> Dict[str, Any]:
        """Return only the architectural genes (excluding lineage metadata)."""
        data = asdict(self)
        for meta_key in ("name", "parent_ids", "operator_used", "hypothesis", "generation"):
            data.pop(meta_key, None)
        return data

    def genome_id(self) -> str:
        """Deterministic short hash uniquely identifying this architectural configuration."""
        payload = json.dumps(self.structural_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["genome_id"] = self.genome_id()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConcurrencyGenome":
        clean = {k: v for k, v in data.items() if k != "genome_id"}
        return cls(**clean)

    def clone(
        self,
        *,
        name: str | None = None,
        operator_used: str = "mutate",
        hypothesis: str = "",
        generation: int | None = None,
        extra_parent_id: str | None = None,
    ) -> "ConcurrencyGenome":
        data = asdict(self)
        parents = [self.genome_id()]
        if extra_parent_id and extra_parent_id not in parents:
            parents.append(extra_parent_id)
        data["parent_ids"] = parents
        data["operator_used"] = operator_used
        data["hypothesis"] = hypothesis
        if name is not None:
            data["name"] = name
        if generation is not None:
            data["generation"] = generation
        return ConcurrencyGenome(**data)

    def normalized(self, min_green_ctx_sms: int = 2) -> "ConcurrencyGenome":
        """Canonicalize physically dependent fields without hiding real bugs."""
        data = asdict(self)
        if data["sm_partition_mode"] == "none":
            data["green_ctx_side_sms"] = 0
            if data["hw_queue_isolation"] == "green_ctx_queue":
                data["hw_queue_isolation"] = "priority_split"
        else:
            if data["green_ctx_side_sms"] < min_green_ctx_sms:
                data["green_ctx_side_sms"] = min_green_ctx_sms
        if (
            data["paradigm"] == "P1_persistent_hook"
            and data["sm_partition_mode"] == "green_ctx_complementary"
        ):
            data["paradigm"] = "P2_green_ctx"
        if data["paradigm"] == "P5_hybrid_dormant" and data["idle_exit_us"] == 0:
            data["idle_exit_us"] = 300
        if data["paradigm"] != "P3_cdp2_tail":
            data["cdp_epoch_us"] = 50
        return ConcurrencyGenome(**data)

    def intrusiveness_score(self) -> float:
        """Compute discrete software-stack intrusiveness score in [0.0, 1.0].

        Lower is better:
        - 0.00: pure user-space stream/kernel without runtime interception
        - +0.10: Stream 0 redirection (or per-thread default stream flag: +0.04)
        - +0.12: cudaDeviceSynchronize / cudaFree yield hook
        - +0.10: cudaLaunchCooperativeKernel yield hook
        - +0.08: SM-count query virtualization hook
        - +0.10: Green Context driver API setup (CUDA 12.4+ dependency)
        """
        score = 0.0
        if self.stream0_policy == "per_thread_default":
            score += 0.04
        elif self.stream0_policy == "redirect_non_blocking":
            score += 0.10
        if self.sync_yield_hook:
            score += 0.12
        if self.coop_yield_hook:
            score += 0.10
        if self.sm_count_hook:
            score += 0.08
        if self.sm_partition_mode != "none":
            score += 0.10
        return round(min(1.0, score), 4)

    def niche_key(self) -> Tuple[str, str]:
        """MAP-Elites 2D behavior descriptor: (paradigm, isolation_tier)."""
        if self.sm_partition_mode == "green_ctx_complementary":
            iso = "hard_sm_partition"
        elif self.sync_yield_hook or self.coop_yield_hook:
            iso = "hook_preemptible"
        elif self.idle_exit_us > 0 or self.paradigm in ("P3_cdp2_tail", "P4_cond_graph"):
            iso = "self_yielding"
        else:
            iso = "unprotected"
        return (self.paradigm, iso)


def build_seed_genomes(min_green_ctx_sms: int = 8) -> List[ConcurrencyGenome]:
    """Construct diverse initial seed frameworks covering naive baseline + P1..P5."""
    return [
        # Seed 0: Classic naive persistent kernel (intentionally hits D1/D2/D3/D4/D5/D6)
        ConcurrencyGenome(
            name="seed0_naive_persistent",
            paradigm="P1_persistent_hook",
            side_threads=256,
            side_regs_per_thread=32,
            side_smem_bytes=64,
            side_stream_flags="blocking",
            side_stream_priority="default",
            stream0_policy="none",
            hw_queue_isolation="none",
            sync_yield_hook=False,
            coop_yield_hook=False,
            sm_count_hook=False,
            sm_partition_mode="none",
            green_ctx_side_sms=0,
            hbm_signal_mode="kernel_1t_static_seq",
            hbm_wait_mode="kernel_1t_spin",
            poll_backoff_ns=1000,
            idle_exit_us=0,
            ready_handshake=False,
            rearm_mode="host_eager",
            operator_used="seed",
            hypothesis="Baseline naive 256-thread persistent kernel to reproduce real-world PyTorch deadlocks.",
        ),
        # Seed 1 (P1): 1-thread Non-blocking Persistent + partial hook baseline
        ConcurrencyGenome(
            name="seed1_p1_1t_persistent",
            paradigm="P1_persistent_hook",
            side_threads=1,
            side_regs_per_thread=24,
            side_smem_bytes=0,
            side_stream_flags="non_blocking",
            side_stream_priority="high",
            stream0_policy="redirect_non_blocking",
            hw_queue_isolation="priority_split",
            sync_yield_hook=True,
            coop_yield_hook=False,
            sm_count_hook=False,
            sm_partition_mode="none",
            green_ctx_side_sms=0,
            hbm_signal_mode="kernel_1t_static_seq",
            hbm_wait_mode="kernel_1t_spin",
            poll_backoff_ns=500,
            idle_exit_us=0,
            ready_handshake=True,
            rearm_mode="host_eager",
            operator_used="seed",
            hypothesis="P1 baseline: 1-thread high-prio non-blocking persistent + sync yield hook.",
        ),
        # Seed 2 (P2): CUDA 12.4+ Green Contexts (initially missing sm_count_hook & sync_yield_hook!)
        ConcurrencyGenome(
            name="seed2_p2_green_ctx_raw",
            paradigm="P2_green_ctx",
            side_threads=1,
            side_regs_per_thread=24,
            side_smem_bytes=0,
            side_stream_flags="non_blocking",
            side_stream_priority="high",
            stream0_policy="redirect_non_blocking",
            hw_queue_isolation="green_ctx_queue",
            sync_yield_hook=False,
            coop_yield_hook=False,
            sm_count_hook=False,
            sm_partition_mode="green_ctx_complementary",
            green_ctx_side_sms=min_green_ctx_sms,
            hbm_signal_mode="kernel_1t_gpu_atomic_seq",
            hbm_wait_mode="stream_wait_value64",
            poll_backoff_ns=200,
            idle_exit_us=0,
            ready_handshake=True,
            rearm_mode="host_eager",
            operator_used="seed",
            hypothesis="P2 baseline: complementary Green Contexts without SM-count hook to expose D5 trap.",
        ),
        # Seed 3 (P3): CDP2 Tail-Launch self-rescheduling 1-thread micro-kernel
        ConcurrencyGenome(
            name="seed3_p3_cdp2_tail",
            paradigm="P3_cdp2_tail",
            side_threads=1,
            side_regs_per_thread=24,
            side_smem_bytes=0,
            side_stream_flags="non_blocking",
            side_stream_priority="high",
            stream0_policy="per_thread_default",
            hw_queue_isolation="priority_split",
            sync_yield_hook=True,
            coop_yield_hook=False,
            sm_count_hook=False,
            sm_partition_mode="none",
            green_ctx_side_sms=0,
            hbm_signal_mode="kernel_1t_gpu_atomic_seq",
            hbm_wait_mode="kernel_1t_spin",
            poll_backoff_ns=200,
            idle_exit_us=0,
            cdp_epoch_us=50,
            ready_handshake=True,
            rearm_mode="host_eager",
            operator_used="seed",
            hypothesis="P3 baseline: GPU-side CDP2 cudaStreamTailLaunch with zero host launches.",
        ),
        # Seed 4 (P4): CUDA 12.4+ Conditional Graph WHILE loop
        ConcurrencyGenome(
            name="seed4_p4_cond_graph",
            paradigm="P4_cond_graph",
            side_threads=1,
            side_regs_per_thread=24,
            side_smem_bytes=0,
            side_stream_flags="non_blocking",
            side_stream_priority="high",
            stream0_policy="redirect_non_blocking",
            hw_queue_isolation="priority_split",
            sync_yield_hook=True,
            coop_yield_hook=True,
            sm_count_hook=False,
            sm_partition_mode="none",
            green_ctx_side_sms=0,
            hbm_signal_mode="kernel_1t_gpu_atomic_seq",
            hbm_wait_mode="stream_wait_value64",
            poll_backoff_ns=100,
            idle_exit_us=0,
            ready_handshake=True,
            rearm_mode="host_eager",
            operator_used="seed",
            hypothesis="P4 baseline: CUDA Graph WHILE conditional node driven by command processor.",
        ),
        # Seed 5 (P5): Hybrid Dormant + Burst-Persistent (self-expiring idle timeout)
        ConcurrencyGenome(
            name="seed5_p5_hybrid_dormant",
            paradigm="P5_hybrid_dormant",
            side_threads=1,
            side_regs_per_thread=24,
            side_smem_bytes=0,
            side_stream_flags="non_blocking",
            side_stream_priority="high",
            stream0_policy="per_thread_default",
            hw_queue_isolation="priority_split",
            sync_yield_hook=False,
            coop_yield_hook=False,
            sm_count_hook=False,
            sm_partition_mode="none",
            green_ctx_side_sms=0,
            hbm_signal_mode="kernel_1t_gpu_atomic_seq",
            hbm_wait_mode="kernel_1t_spin",
            poll_backoff_ns=200,
            idle_exit_us=300,
            ready_handshake=True,
            rearm_mode="host_lazy_on_signal",
            operator_used="seed",
            hypothesis="P5 baseline: self-expiring burst persistent worker with zero hooks and lazy re-arm.",
        ),
    ]
