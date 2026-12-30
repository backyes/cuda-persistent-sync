"""Dual-backend execution interfaces for SimBackend and real CudaBackend."""
from rsi.backends.base import (
    ExecutionBackend,
    GPU_PROFILES,
    GpuProfile,
    PerfReport,
    SpecTaggedParam,
    StaticAuditReport,
    TortureCaseResult,
    TortureCaseSpec,
)

__all__ = [
    "ExecutionBackend",
    "GPU_PROFILES",
    "GpuProfile",
    "PerfReport",
    "SpecTaggedParam",
    "StaticAuditReport",
    "TortureCaseResult",
    "TortureCaseSpec",
]
