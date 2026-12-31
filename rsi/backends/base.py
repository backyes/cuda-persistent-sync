"""Abstract execution backend contract and GPU hardware profile definitions.

Every hardware assumption in GpuProfile is explicitly tagged with either:
- CUDA_SPEC: guaranteed by the CUDA Programming Guide / driver specification
- NEEDS_SILICON: microarchitecture/driver-dependent parameter to calibrate on real GPU
- SILICON_CALIBRATED: measured directly on target silicon via CudaBackend.calibrate()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from rsi.core.genome import ConcurrencyGenome


@dataclass(frozen=True)
class SpecTaggedParam:
    """A hardware parameter explicitly tagged with its provenance/confidence."""

    value: float
    unit: str
    tag: str  # "CUDA_SPEC" | "NEEDS_SILICON" | "SILICON_CALIBRATED"
    note: str = ""


@dataclass
class GpuProfile:
    """Hardware profile for a target single NVIDIA GPU."""

    name: str
    arch: str
    total_sms: int
    max_warps_per_sm: int
    regs_per_sm: int
    smem_bytes_per_sm: int
    green_ctx_min_sms: int
    supports_green_ctx: bool
    supports_cond_graph: bool
    supports_stream_mem_ops: bool

    # Microarchitecture timing & behavior assumptions (explicitly tagged)
    host_launch_overhead_us: SpecTaggedParam
    hbm_sync_rtt_us: SpecTaggedParam
    hw_wait_value_us: SpecTaggedParam
    hw_write_value_us: SpecTaggedParam
    cdp_tail_gap_us: SpecTaggedParam
    cond_graph_loop_us: SpecTaggedParam
    sync_yield_drain_us: SpecTaggedParam
    green_ctx_blocks_device_sync: SpecTaggedParam  # 1.0 = yes, 0.0 = no

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


GPU_PROFILES: Dict[str, GpuProfile] = {
    "hopper_h100": GpuProfile(
        name="hopper_h100",
        arch="sm_90",
        total_sms=132,
        max_warps_per_sm=64,
        regs_per_sm=65536,
        smem_bytes_per_sm=228 * 1024,
        green_ctx_min_sms=8,
        supports_green_ctx=True,
        supports_cond_graph=True,
        supports_stream_mem_ops=True,
        host_launch_overhead_us=SpecTaggedParam(
            7.5, "us", "NEEDS_SILICON", "CUDA host-side launch latency on PCIe Gen5"
        ),
        hbm_sync_rtt_us=SpecTaggedParam(
            0.85, "us", "NEEDS_SILICON", "Cross-SM HBM acquire/release visibility RTT"
        ),
        hw_wait_value_us=SpecTaggedParam(
            0.70, "us", "NEEDS_SILICON", "cuStreamWaitValue64 command-processor reaction"
        ),
        hw_write_value_us=SpecTaggedParam(
            0.45, "us", "NEEDS_SILICON", "cuStreamWriteValue64 frontend write overhead"
        ),
        cdp_tail_gap_us=SpecTaggedParam(
            3.2, "us", "NEEDS_SILICON", "CDP2 cudaStreamTailLaunch inter-CTA gap"
        ),
        cond_graph_loop_us=SpecTaggedParam(
            2.1, "us", "NEEDS_SILICON", "CUDA 12.4 WHILE conditional graph loop overhead"
        ),
        sync_yield_drain_us=SpecTaggedParam(
            2.2, "us", "NEEDS_SILICON", "Mapped host stop_flag write to SM exit latency"
        ),
        green_ctx_blocks_device_sync=SpecTaggedParam(
            1.0,
            "bool",
            "NEEDS_SILICON",
            "Conservative assumption: cudaDeviceSynchronize drains all Green Contexts on device",
        ),
    ),
    "hopper_h20": GpuProfile(
        name="hopper_h20",
        arch="sm_90",
        total_sms=78,
        max_warps_per_sm=64,
        regs_per_sm=65536,
        smem_bytes_per_sm=228 * 1024,
        green_ctx_min_sms=8,
        supports_green_ctx=True,
        supports_cond_graph=True,
        supports_stream_mem_ops=True,
        host_launch_overhead_us=SpecTaggedParam(
            7.5, "us", "NEEDS_SILICON", "CUDA host-side launch latency on Hopper H20"
        ),
        hbm_sync_rtt_us=SpecTaggedParam(
            0.90, "us", "NEEDS_SILICON", "Cross-SM HBM3/L2 acquire/release visibility RTT on H20"
        ),
        hw_wait_value_us=SpecTaggedParam(
            0.75, "us", "NEEDS_SILICON", "cuStreamWaitValue64 command-processor reaction on H20"
        ),
        hw_write_value_us=SpecTaggedParam(
            0.45, "us", "NEEDS_SILICON", "cuStreamWriteValue64 frontend write overhead on H20"
        ),
        cdp_tail_gap_us=SpecTaggedParam(
            3.2, "us", "NEEDS_SILICON", "CDP2 cudaStreamTailLaunch inter-CTA gap on H20"
        ),
        cond_graph_loop_us=SpecTaggedParam(
            2.1, "us", "NEEDS_SILICON", "CUDA 12.4 WHILE conditional graph loop overhead on H20"
        ),
        sync_yield_drain_us=SpecTaggedParam(
            2.2, "us", "NEEDS_SILICON", "Mapped host stop_flag write to SM exit latency on H20"
        ),
        green_ctx_blocks_device_sync=SpecTaggedParam(
            1.0,
            "bool",
            "NEEDS_SILICON",
            "Conservative assumption: cudaDeviceSynchronize drains all Green Contexts on device",
        ),
    ),
    "ampere_a100": GpuProfile(
        name="ampere_a100",
        arch="sm_80",
        total_sms=108,
        max_warps_per_sm=64,
        regs_per_sm=65536,
        smem_bytes_per_sm=164 * 1024,
        green_ctx_min_sms=2,
        supports_green_ctx=True,
        supports_cond_graph=True,
        supports_stream_mem_ops=True,
        host_launch_overhead_us=SpecTaggedParam(
            9.0, "us", "NEEDS_SILICON", "CUDA host launch latency on Ampere"
        ),
        hbm_sync_rtt_us=SpecTaggedParam(
            1.1, "us", "NEEDS_SILICON", "Cross-SM L2/HBM acquire/release RTT on A100"
        ),
        hw_wait_value_us=SpecTaggedParam(
            0.95, "us", "NEEDS_SILICON", "cuStreamWaitValue64 reaction latency on A100"
        ),
        hw_write_value_us=SpecTaggedParam(
            0.55, "us", "NEEDS_SILICON", "cuStreamWriteValue64 write overhead"
        ),
        cdp_tail_gap_us=SpecTaggedParam(
            4.0, "us", "NEEDS_SILICON", "CDP2 tail-launch inter-CTA gap"
        ),
        cond_graph_loop_us=SpecTaggedParam(
            2.8, "us", "NEEDS_SILICON", "Conditional graph loop turnaround"
        ),
        sync_yield_drain_us=SpecTaggedParam(
            2.8, "us", "NEEDS_SILICON", "Host mapped stop_flag drain latency"
        ),
        green_ctx_blocks_device_sync=SpecTaggedParam(
            1.0,
            "bool",
            "NEEDS_SILICON",
            "Conservative assumption: cudaDeviceSynchronize drains all Green Contexts on device",
        ),
    ),
    "ada_4090": GpuProfile(
        name="ada_4090",
        arch="sm_89",
        total_sms=128,
        max_warps_per_sm=48,
        regs_per_sm=65536,
        smem_bytes_per_sm=100 * 1024,
        green_ctx_min_sms=2,
        supports_green_ctx=True,
        supports_cond_graph=True,
        supports_stream_mem_ops=True,
        host_launch_overhead_us=SpecTaggedParam(
            6.8, "us", "NEEDS_SILICON", "Host launch latency on RTX 4090"
        ),
        hbm_sync_rtt_us=SpecTaggedParam(
            0.90, "us", "NEEDS_SILICON", "Cross-SM L2/VRAM acquire/release RTT"
        ),
        hw_wait_value_us=SpecTaggedParam(
            0.80, "us", "NEEDS_SILICON", "cuStreamWaitValue64 reaction latency"
        ),
        hw_write_value_us=SpecTaggedParam(
            0.50, "us", "NEEDS_SILICON", "cuStreamWriteValue64 write overhead"
        ),
        cdp_tail_gap_us=SpecTaggedParam(
            3.5, "us", "NEEDS_SILICON", "CDP2 tail-launch inter-CTA gap"
        ),
        cond_graph_loop_us=SpecTaggedParam(
            2.4, "us", "NEEDS_SILICON", "Conditional graph loop turnaround"
        ),
        sync_yield_drain_us=SpecTaggedParam(
            2.4, "us", "NEEDS_SILICON", "Host mapped stop_flag drain latency"
        ),
        green_ctx_blocks_device_sync=SpecTaggedParam(
            1.0,
            "bool",
            "NEEDS_SILICON",
            "Conservative assumption: cudaDeviceSynchronize drains all Green Contexts on device",
        ),
    ),
    "stress_8sm": GpuProfile(
        name="stress_8sm",
        arch="sm_80_stress",
        total_sms=8,
        max_warps_per_sm=48,
        regs_per_sm=65536,
        smem_bytes_per_sm=100 * 1024,
        green_ctx_min_sms=2,
        supports_green_ctx=True,
        supports_cond_graph=True,
        supports_stream_mem_ops=True,
        host_launch_overhead_us=SpecTaggedParam(
            8.0, "us", "NEEDS_SILICON", "Stress-GPU host launch latency"
        ),
        hbm_sync_rtt_us=SpecTaggedParam(
            0.95, "us", "NEEDS_SILICON", "Stress-GPU cross-SM RTT"
        ),
        hw_wait_value_us=SpecTaggedParam(
            0.85, "us", "NEEDS_SILICON", "Stress-GPU WaitValue latency"
        ),
        hw_write_value_us=SpecTaggedParam(
            0.50, "us", "NEEDS_SILICON", "Stress-GPU WriteValue latency"
        ),
        cdp_tail_gap_us=SpecTaggedParam(
            3.5, "us", "NEEDS_SILICON", "Stress-GPU CDP2 tail gap"
        ),
        cond_graph_loop_us=SpecTaggedParam(
            2.5, "us", "NEEDS_SILICON", "Stress-GPU conditional graph loop overhead"
        ),
        sync_yield_drain_us=SpecTaggedParam(
            2.5, "us", "NEEDS_SILICON", "Stress-GPU yield drain latency"
        ),
        green_ctx_blocks_device_sync=SpecTaggedParam(
            1.0, "bool", "NEEDS_SILICON", "Conservative device sync drains Green Contexts"
        ),
    ),
}


@dataclass
class StaticAuditReport:
    """Tier 0 static resource and intrusiveness audit result."""

    passed: bool
    violations: List[str] = field(default_factory=list)
    side_threads: int = 1
    estimated_regs_per_thread: int = 24
    estimated_smem_bytes: int = 0
    sm_footprint_pct: float = 0.0
    intrusiveness_score: float = 0.0
    nvcc_checked: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TortureCaseSpec:
    """Specification of a single-GPU deadlock torture test case."""

    case_id: str
    category: str  # D1..D6 or ADV_*
    description: str
    main_uses_stream0: bool = False
    max_connections: int = 32
    inject_device_sync: bool = False
    inject_cuda_free: bool = False
    double_empty_cache: bool = False
    inject_full_sm_saturation: bool = False
    saturation_bidirectional_wait: bool = False
    inject_cooperative_launch: bool = False
    inject_handwritten_full_sm_barrier: bool = False
    capture_cuda_graph: bool = False
    graph_replays: int = 100
    multi_main_streams: int = 1
    sync_storm_count: int = 0
    override_gpu_profile: Optional[str] = None
    num_ticks: int = 200
    timeout_s: float = 5.0
    origin: str = "canonical"  # "canonical" | "meta_adversarial"


@dataclass
class TortureCaseResult:
    """Result of executing one deadlock torture test."""

    case_id: str
    category: str
    passed: bool
    status: str  # "PASS" | "DEADLOCK" | "ERROR" | "CHECKSUM_FAIL" | "TIMEOUT"
    hang_phase: str = ""
    deadlock_cycle: List[str] = field(default_factory=list)
    root_cause_tag: str = ""
    details: str = ""
    host_launches: int = 0
    verified_ticks: int = 0
    elapsed_sim_us: float = 0.0
    spec_tags_triggered: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PerfReport:
    """Tier 2 multi-regime microsecond concurrency performance metrics."""

    passed_sla: bool
    react_p50_us: float
    react_p99_us: float
    rtt_p50_us: float
    rtt_p99_us: float
    main_slowdown_p50_pct: float
    main_slowdown_p99_pct: float
    host_launch_ratio: float
    host_launches_total: int
    verified_ticks: int
    sm_footprint_pct: float
    l2_contention_pct: float
    side_starvation_events: int
    regime_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)
    bottleneck_tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExecutionBackend(ABC):
    """Unified interface implemented by SimBackend (CPU) and CudaBackend (real GPU)."""

    backend_name: str = "abstract"

    def __init__(self, gpu_profile: GpuProfile):
        self.gpu_profile = gpu_profile

    @abstractmethod
    def run_torture_case(
        self, genome: ConcurrencyGenome, case: TortureCaseSpec
    ) -> TortureCaseResult:
        """Execute one deadlock torture case and return mechanistic diagnostics."""

    @abstractmethod
    def run_pure_main_baseline(self, case: TortureCaseSpec) -> TortureCaseResult:
        """Sanity-check a torture case against a pure main model with NO side stream."""

    @abstractmethod
    def run_perf_benchmark(
        self, genome: ConcurrencyGenome, seed: int = 42
    ) -> PerfReport:
        """Run A/B/A/B interleaved microsecond scheduling benchmark across regimes."""
