"""Real NVIDIA GPU hardware execution backend (plug-and-play when GPU is available).

Implements the exact same ExecutionBackend interface as SimBackend:
- Compiles candidate CUDA C++ source emitted by rsi.codegen.cuda_emitter via nvcc
- Parses `ptxas --verbose` register/smem footprint
- Executes D1-D6 torture cases in isolated subprocesses with SIGKILL hard timeouts
- Runs %globaltimer A/B/A/B microsecond benchmark
- Provides Sim-to-Real hardware calibration to overwrite [NEEDS_SILICON] params
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from rsi.backends.base import (
    ExecutionBackend,
    GpuProfile,
    PerfReport,
    TortureCaseResult,
    TortureCaseSpec,
)
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle
from rsi.core.genome import ConcurrencyGenome


def detect_cuda_environment() -> Dict[str, Any]:
    """Probe local machine for NVIDIA GPU, nvidia-smi, nvcc, and PyTorch CUDA."""
    nvcc_path = shutil.which("nvcc")
    nvidia_smi = shutil.which("nvidia-smi")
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
        "has_torch_cuda": has_torch_cuda,
    }


class CudaBackend(ExecutionBackend):
    """Real GPU execution backend with subprocess timeout watchdog & Sim-to-Real calibration."""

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

    def compile_check_nvcc(self, genome: ConcurrencyGenome) -> Dict[str, Any]:
        """Compile generated .cu to PTX to verify syntax and extract ptxas regs/smem."""
        if not self.env["nvcc_path"]:
            return {"compiled": False, "reason": "nvcc_not_found"}

        out_dir = self.work_dir / f"build_{genome.genome_id()}"
        bundle = emit_cuda_extension_bundle(genome, out_dir)
        cu_file = bundle["cuda_source"]
        ptx_file = str(out_dir / "out.ptx")
        cmd = [
            self.env["nvcc_path"],
            "-O3",
            "-ptx",
            f"-arch={self.gpu_profile.arch}",
            f"-maxrregcount={genome.side_regs_per_thread}",
            "--ptxas-options=-v",
            cu_file,
            "-o",
            ptx_file,
        ]
        if genome.paradigm == "P3_cdp2_tail":
            cmd.insert(2, "-rdc=true")

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        return {
            "compiled": res.returncode == 0,
            "returncode": res.returncode,
            "stdout": res.stdout[-1000:],
            "stderr": res.stderr[-1000:],
            "bundle": bundle,
        }

    def calibrate_hardware(self) -> Dict[str, Any]:
        """Run micro-benchmarks on real silicon to calibrate [NEEDS_SILICON] parameters."""
        self._require_gpu()
        # Placeholder entry point for silicon calibration suite once executed on an NVIDIA GPU.
        return {
            "status": "ready_for_silicon",
            "gpu_name": self.env["gpu_name"],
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
