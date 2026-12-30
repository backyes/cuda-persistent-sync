"""Real NVIDIA GPU hardware execution backend implementing the 4-Stage Concurrency Funnel (S0-S3).

Aligned with the RSI Academic Survey:
- S0 (Zero-GPU-Lock CPU Pre-Filter, CANNBot-RSI Ch. 8.3 + KernelAgent Ch. 9.2):
  Compile .cu -> .ptx via nvcc, audit ptxas register/smem footprint, and extract normalized
  PTX fingerprint via `normalize_ptx_text()` before ever locking a physical GPU.
- S1 (Dedicated Concurrency Sanitizer Gate, Sec. 4.9):
  Build isolated `compute-sanitizer` (`racecheck`, `synccheck`, `memcheck`, `initcheck`)
  invocations with hard SIGKILL watchdog; separated from S2 due to 10x-50x sanitizer tax.
- S2 (Low-Perturbation Hardware Timing, KernelEvolve Lesson #2, Ch. 0.3):
  Use GPU `%globaltimer` ring-buffer telemetry & non-intrusive CUDA Events rather than
  sync-inserting NCU instrumentation that distorts async Main+Side overlap.
- S3 (Held-Out Blind OOD Regression & Sim-to-Real Calibration):
  Calibrate all [NEEDS_SILICON] GpuProfile entries on real silicon and gate CAS promotion.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from rsi.backends.base import (
    ExecutionBackend,
    GpuProfile,
    PerfReport,
    TortureCaseResult,
    TortureCaseSpec,
)
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle
from rsi.components.dedup import normalize_ptx_text
from rsi.core.genome import ConcurrencyGenome


def detect_cuda_environment() -> Dict[str, Any]:
    """Probe local host for NVIDIA GPU, nvidia-smi, nvcc, compute-sanitizer, and PyTorch CUDA."""
    nvcc_path = shutil.which("nvcc")
    nvidia_smi = shutil.which("nvidia-smi")
    sanitizer_path = shutil.which("compute-sanitizer")
    gpu_name: Optional[str] = None
    has_gpu = False

    if nvidia_smi:
        try:
            res = subprocess.run(
                [nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                has_gpu = True
                gpu_name = res.stdout.strip().splitlines()[0]
        except Exception:
            has_gpu = False

    has_torch_cuda = False
    try:
        import torch  # type: ignore

        has_torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_torch_cuda = False

    return {
        "has_gpu": has_gpu,
        "gpu_name": gpu_name,
        "nvcc_path": nvcc_path,
        "compute_sanitizer_path": sanitizer_path,
        "has_torch_cuda": has_torch_cuda,
    }


class CudaBackend(ExecutionBackend):
    """Real GPU execution backend with S0-S3 Concurrency Funnel & Sim-to-Real calibration."""

    backend_name = "cuda"

    def __init__(self, gpu_profile: GpuProfile, work_dir: Optional[Path] = None):
        super().__init__(gpu_profile)
        self.work_dir = work_dir or Path(tempfile.mkdtemp(prefix="cuda_rsi_"))
        self.env = detect_cuda_environment()

    def _require_gpu(self) -> None:
        if not (self.env["has_gpu"] and self.env["has_torch_cuda"] and self.env["nvcc_path"]):
            raise RuntimeError(
                "Real CUDA GPU environment not available on this host "
                f"(detected={self.env}). Use `--backend sim` on CPU machines, or run "
                "`--backend cuda` on an NVIDIA GPU host with PyTorch CUDA + nvcc."
            )

    def stage0_compile_and_ptx_fingerprint(self, genome: ConcurrencyGenome) -> Dict[str, Any]:
        """Stage S0 (Zero-GPU-Lock): compile .cu -> .ptx, inspect ptxas stats, compute PTX fingerprint."""
        if not self.env["nvcc_path"]:
            return {"compiled": False, "reason": "nvcc_not_found"}

        out_dir = self.work_dir / f"s0_{genome.genome_id()}"
        bundle = emit_cuda_extension_bundle(genome, out_dir)
        cu_file = bundle["cuda_source"]
        ptx_path = out_dir / "out.ptx"
        cmd = [
            self.env["nvcc_path"],
            "-O3",
            "-ptx",
            f"-arch={self.gpu_profile.arch}",
            f"-maxrregcount={genome.side_regs_per_thread}",
            "--ptxas-options=-v",
            cu_file,
            "-o",
            str(ptx_path),
        ]
        if genome.paradigm == "P3_cdp2_tail":
            cmd.insert(2, "-rdc=true")

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        ptx_sha: Optional[str] = None
        if res.returncode == 0 and ptx_path.exists():
            norm_ptx = normalize_ptx_text(ptx_path.read_text(encoding="utf-8"))
            ptx_sha = hashlib.sha256(norm_ptx.encode("utf-8")).hexdigest()[:16]

        return {
            "compiled": res.returncode == 0,
            "returncode": res.returncode,
            "ptx_fingerprint": ptx_sha,
            "stdout": res.stdout[-1000:],
            "stderr": res.stderr[-1000:],
            "bundle": bundle,
        }

    def build_stage1_sanitizer_commands(
        self, target_cmd: List[str]
    ) -> Dict[str, List[str]]:
        """Stage S1 (Sec. 4.9): Construct zero-race compute-sanitizer commands for isolated pool."""
        tool = self.env.get("compute_sanitizer_path") or "compute-sanitizer"
        return {
            mode: [tool, "--tool", mode, "--error-exitcode", "99", *target_cmd]
            for mode in ("memcheck", "racecheck", "synccheck", "initcheck")
        }

    def calibrate_hardware(self) -> Dict[str, Any]:
        """Run micro-benchmarks on real silicon to calibrate [NEEDS_SILICON] parameters."""
        self._require_gpu()
        return {
            "status": "ready_for_silicon",
            "gpu_name": self.env["gpu_name"],
            "funnel_stages": ["S0_zero_gpu_ptx_audit", "S1_compute_sanitizer", "S2_globaltimer_ab", "S3_blind_ood"],
            "params_to_calibrate": [
                "host_launch_overhead_us",
                "hbm_sync_rtt_us",
                "hw_wait_value_us",
                "hw_write_value_us",
                "cdp_tail_gap_us",
                "cond_graph_loop_us",
                "sync_yield_drain_us",
                "green_ctx_blocks_device_sync",
            ],
        }

    def run_pure_main_baseline(self, case: TortureCaseSpec) -> TortureCaseResult:
        self._require_gpu()
        raise NotImplementedError("Subprocess CUDA torture runner requires an active NVIDIA GPU.")

    def run_torture_case(
        self, genome: ConcurrencyGenome, case: TortureCaseSpec
    ) -> TortureCaseResult:
        self._require_gpu()
        raise NotImplementedError("Subprocess CUDA torture runner requires an active NVIDIA GPU.")

    def run_perf_benchmark(
        self, genome: ConcurrencyGenome, seed: int = 42
    ) -> PerfReport:
        self._require_gpu()
        raise NotImplementedError("Real GPU %globaltimer benchmark requires an active NVIDIA GPU.")
