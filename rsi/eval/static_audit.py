"""Tier 0 static resource, structural validity, and non-intrusiveness audit."""

from __future__ import annotations

from typing import List

from rsi.backends.base import GpuProfile, StaticAuditReport
from rsi.backends.sim_backend import estimate_sm_footprint_pct
from rsi.core.genome import ConcurrencyGenome, PARADIGMS


def run_static_audit(
    genome: ConcurrencyGenome,
    profile: GpuProfile,
    *,
    max_side_threads: int = 256,
    max_regs_per_thread: int = 64,
    max_smem_bytes: int = 4096,
) -> StaticAuditReport:
    """Enforce hard resource & architectural guardrails before running GPU/Sim tests."""
    violations: List[str] = []

    if genome.paradigm not in PARADIGMS:
        violations.append(f"Unknown paradigm: {genome.paradigm}")
    if genome.side_threads < 1 or genome.side_threads > max_side_threads:
        violations.append(
            f"side_threads={genome.side_threads} out of allowed range [1, {max_side_threads}]"
        )
    if genome.side_regs_per_thread < 16 or genome.side_regs_per_thread > max_regs_per_thread:
        violations.append(
            f"side_regs_per_thread={genome.side_regs_per_thread} out of range [16, {max_regs_per_thread}]"
        )
    if genome.side_smem_bytes < 0 or genome.side_smem_bytes > max_smem_bytes:
        violations.append(
            f"side_smem_bytes={genome.side_smem_bytes} exceeds limit {max_smem_bytes}"
        )
    if genome.sm_partition_mode != "none":
        if not profile.supports_green_ctx:
            violations.append(f"Target GPU {profile.name} does not support Green Contexts")
        if genome.green_ctx_side_sms >= profile.total_sms:
            violations.append(
                f"green_ctx_side_sms={genome.green_ctx_side_sms} leaves 0 SMs for main model"
            )
    if genome.paradigm == "P4_cond_graph" and not profile.supports_cond_graph:
        violations.append(f"Target GPU {profile.name} does not support Conditional Graphs")
    if (
        genome.hbm_wait_mode == "stream_wait_value64"
        or genome.hbm_signal_mode == "stream_write_value64"
        or genome.rearm_mode == "hw_wait_value_wakeup"
    ) and not profile.supports_stream_mem_ops:
        violations.append(f"Target GPU {profile.name} does not support Stream Memory Ops")

    sm_pct = estimate_sm_footprint_pct(genome, profile)
    intrusiveness = genome.intrusiveness_score()

    return StaticAuditReport(
        passed=len(violations) == 0,
        violations=violations,
        side_threads=genome.side_threads,
        estimated_regs_per_thread=genome.side_regs_per_thread,
        estimated_smem_bytes=genome.side_smem_bytes,
        sm_footprint_pct=sm_pct,
        intrusiveness_score=intrusiveness,
        nvcc_checked=False,
    )
