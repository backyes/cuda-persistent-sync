"""Real NVIDIA GPU hardware execution backend implementing the complete S0-S3 Concurrency Funnel.

Zero placeholder stubs — ready to compile & execute immediately on any NVIDIA GPU host:
- S0 (Zero-GPU-Lock CPU Pre-Filter):
  * `compile_hook_shim()` builds re-entrancy-safe `LD_PRELOAD` shim via `gcc -Wall -Wextra -Werror`
  * `stage0_compile_and_ptx_fingerprint()` compiles `.cu -> .ptx`, parses `ptxas`, normalizes PTX
  * `compile_candidate_so()` compiles `libcandidate_<gid>.so` shared runtime
- S1 (Isolated `compute-sanitizer` Zero-Race Gate):
  * `run_stage1_sanitizer()` runs `memcheck / racecheck / synccheck / initcheck` under hard watchdog
- S2 (Process-Group SIGKILL Watchdog Torture & `%globaltimer` Perf):
  * `run_torture_case()` & `run_perf_benchmark()` launch `rsi/cuda_runtime/gpu_worker.py` in an
    isolated session (`start_new_session=True`) with `LD_PRELOAD` and `CUDA_DEVICE_MAX_CONNECTIONS`
  * If a candidate deadlocks the GPU past `timeout_s`, parent kills the entire process group via
    `SIGKILL`, reads `--phase-file`, and emits exact `hang_phase` + `root_cause_tag`
- S3 (Sim-to-Real Silicon Calibration):
  * `calibrate_hardware()` measures all `[NEEDS_SILICON]` timings plus an empirical watchdog probe
    of whether `cudaDeviceSynchronize()` blocks a Green Context resident kernel on the target driver.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from rsi.backends.base import (
    ExecutionBackend,
    GpuProfile,
    PerfReport,
    TortureCaseResult,
    TortureCaseSpec,
)
from rsi.backends.sim_backend import estimate_sm_footprint_pct
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle
from rsi.components.dedup import normalize_ptx_text
from rsi.core.genome import ConcurrencyGenome


_PHASE_TO_ROOT_CAUSE: Dict[str, str] = {
    "INIT": "INIT_OR_READY_TIMEOUT",
    "FIRST_SIGNAL_STREAM0": "D1_STREAM0_IMPLICIT_SYNC",
    "HYPERQ_HANDSHAKE": "D2_HYPERQ_HOL_BLOCKING",
    "DEVICE_SYNC_OR_CUDA_FREE": "D3_DEVICE_SYNC_DEADLOCK",
    "SM_SATURATION_BIDIRECTIONAL": "D4_SM_SATURATION_STARVATION",
    "COOPERATIVE_KERNEL_RESIDENCY": "D5_COOP_SM_RESIDENCY_DEADLOCK",
    "HANDWRITTEN_FULL_SM_BARRIER": "D5_HANDWRITTEN_BARRIER_UNHOOKED",
    "CUDA_GRAPH_REPLAY": "D6_GRAPH_STATIC_SEQ_STALL",
    "STEADY_CHECKSUM": "STEADY_STATE_HANG",
    "TEARDOWN": "TEARDOWN_DRAIN_HANG",
}

_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")


def detect_cuda_environment() -> Dict[str, Any]:
    """Probe local host for NVIDIA GPU, nvidia-smi, nvcc, gcc, compute-sanitizer, and PyTorch CUDA."""
    nvcc_path = shutil.which("nvcc")
    gcc_path = shutil.which("gcc")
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
        "gcc_path": gcc_path,
        "compute_sanitizer_path": sanitizer_path,
        "has_torch_cuda": has_torch_cuda,
    }


def _format_subprocess_failure(label: str, proc_out: Dict[str, Any]) -> str:
    """Format full subprocess diagnostics (never swallowing empty stderr on timeout/SIGKILL)."""
    stdout_tail = (proc_out.get("stdout") or "").strip()[-1000:] or "<empty>"
    stderr_tail = (proc_out.get("stderr") or "").strip()[-1000:] or "<empty>"
    return (
        f"{label} (timed_out={proc_out.get('timed_out')}, "
        f"returncode={proc_out.get('returncode')}, "
        f"last_phase={proc_out.get('last_phase', 'UNKNOWN')})\n"
        f"--- stdout (tail) ---\n{stdout_tail}\n"
        f"--- stderr (tail) ---\n{stderr_tail}"
    )


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_isolated_subprocess(
    cmd: List[str],
    *,
    env: Dict[str, str],
    timeout_s: float,
    phase_file: Path,
) -> Dict[str, Any]:
    """Run a command in an isolated session with hard process-group SIGKILL timeout watchdog."""
    phase_file.write_text("SPAWNING", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return {
            "timed_out": False,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "last_phase": phase_file.read_text(encoding="utf-8").strip()
            if phase_file.exists()
            else "UNKNOWN",
        }
    except subprocess.TimeoutExpired:
        _kill_process_group(proc.pid)
        stdout, stderr = proc.communicate()
        last_phase = (
            phase_file.read_text(encoding="utf-8").strip()
            if phase_file.exists()
            else "UNKNOWN"
        )
        return {
            "timed_out": True,
            "returncode": -9,
            "stdout": stdout,
            "stderr": stderr,
            "last_phase": last_phase,
        }
    except BaseException:
        # Ensure Ctrl-C / SIGTERM / parent error never leaves an orphaned GPU worker behind.
        _kill_process_group(proc.pid)
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        raise


class CudaBackend(ExecutionBackend):
    """Real GPU execution backend with S0-S3 Concurrency Funnel, SIGKILL watchdog, and calibration."""

    backend_name = "cuda"

    def __init__(
        self,
        gpu_profile: GpuProfile,
        *,
        work_dir: Optional[Path] = None,
        device_id: int = 0,
        enable_stage1_sanitizer: bool = False,
    ):
        super().__init__(gpu_profile)
        self.work_dir = work_dir or Path(tempfile.mkdtemp(prefix="cuda_rsi_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.device_id = device_id
        self.enable_stage1_sanitizer = enable_stage1_sanitizer
        self.env = detect_cuda_environment()
        self._runtime_dir = Path(__file__).resolve().parents[1] / "cuda_runtime"
        self._torture_so_path: Optional[Path] = None
        self._candidate_cache: Dict[str, Tuple[Path, Path]] = {}

    def _require_gpu(self) -> None:
        if not (self.env["has_gpu"] and self.env["nvcc_path"] and self.env["gcc_path"]):
            raise RuntimeError(
                "Real CUDA GPU + nvcc + gcc environment not available on this host "
                f"(detected={self.env}). Use `--backend sim` on CPU machines, or run "
                "`--backend cuda` on an NVIDIA GPU host."
            )

    def _needs_preload_hook(self, genome: ConcurrencyGenome) -> bool:
        return bool(
            genome.sync_yield_hook
            or genome.coop_yield_hook
            or genome.sm_count_hook
            or genome.stream0_policy == "redirect_non_blocking"
        )

    # -------------------- Stage S0: Zero-GPU-Lock Compilation & PTX Audit --------------------
    def compile_hook_shim(
        self, genome: ConcurrencyGenome, out_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """Compile generated LD_PRELOAD hook_shim.c using gcc -Wall -Wextra -Werror (works on CPU!)."""
        if not self.env["gcc_path"]:
            return {"compiled": False, "reason": "gcc_not_found"}

        target_dir = out_dir or (self.work_dir / f"cand_{genome.genome_id()}")
        bundle = emit_cuda_extension_bundle(genome, target_dir)
        shim_c = Path(bundle["hook_shim"])
        shim_so = target_dir / f"libhook_shim_{genome.genome_id()}.so"
        cmd = [
            self.env["gcc_path"],
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(shim_c),
            "-ldl",
            "-o",
            str(shim_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        return {
            "compiled": res.returncode == 0,
            "returncode": res.returncode,
            "so_path": str(shim_so),
            "stderr": res.stderr[-1000:],
            "bundle": bundle,
        }

    def stage0_compile_and_ptx_fingerprint(self, genome: ConcurrencyGenome) -> Dict[str, Any]:
        """Stage S0: compile .cu -> .ptx, parse ptxas regs/smem, and compute KernelAgent PTX hash."""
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
        regs_match = _PTXAS_REGS_RE.search(res.stderr)
        smem_match = _PTXAS_SMEM_RE.search(res.stderr)
        if res.returncode == 0 and ptx_path.exists():
            norm_ptx = normalize_ptx_text(ptx_path.read_text(encoding="utf-8"))
            ptx_sha = hashlib.sha256(norm_ptx.encode("utf-8")).hexdigest()[:16]

        return {
            "compiled": res.returncode == 0,
            "returncode": res.returncode,
            "ptx_fingerprint": ptx_sha,
            "ptxas_regs": int(regs_match.group(1)) if regs_match else None,
            "ptxas_smem_bytes": int(smem_match.group(1)) if smem_match else None,
            "stdout": res.stdout[-1000:],
            "stderr": res.stderr[-1000:],
            "bundle": bundle,
        }

    def compile_candidate_so(self, genome: ConcurrencyGenome) -> Tuple[Path, Path]:
        """Compile both libcandidate_<gid>.so and libhook_shim_<gid>.so (cached by genome_id)."""
        gid = genome.genome_id()
        if gid in self._candidate_cache:
            cand_so, shim_so = self._candidate_cache[gid]
            if cand_so.exists() and shim_so.exists():
                return cand_so, shim_so

        self._require_gpu()
        out_dir = self.work_dir / f"cand_{gid}"
        shim_res = self.compile_hook_shim(genome, out_dir=out_dir)
        if not shim_res["compiled"]:
            raise RuntimeError(f"Failed to compile hook shim: {shim_res['stderr']}")
        shim_so = Path(shim_res["so_path"])
        cu_file = Path(shim_res["bundle"]["cuda_source"])
        cand_so = out_dir / f"libcandidate_{gid}.so"

        cmd = [
            self.env["nvcc_path"],
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-O3",
            f"-arch={self.gpu_profile.arch}",
            f"-maxrregcount={genome.side_regs_per_thread}",
            "-DSIDE_SAFETY_TIMEOUT_NS=15000000000ULL",
            str(cu_file),
            "-o",
            str(cand_so),
            "-lcuda",
        ]
        if genome.paradigm == "P3_cdp2_tail":
            cmd.insert(5, "-rdc=true")
            cmd.append("-lcudadevrt")
        if genome.stream0_policy == "per_thread_default":
            cmd.insert(5, "--default-stream")
            cmd.insert(6, "per-thread")

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc compile failed for {gid}:\n{res.stderr[-1500:]}")

        self._candidate_cache[gid] = (cand_so, shim_so)
        return cand_so, shim_so

    def ensure_torture_so(self) -> Path:
        """Build rsi/cuda_runtime/libtorture_kernels.so once per session."""
        if self._torture_so_path and self._torture_so_path.exists():
            return self._torture_so_path
        self._require_gpu()
        src = self._runtime_dir / "torture_kernels.cu"
        out_so = self.work_dir / "libtorture_kernels.so"
        cmd = [
            self.env["nvcc_path"],
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-O3",
            f"-arch={self.gpu_profile.arch}",
            "-rdc=true",
            str(src),
            "-o",
            str(out_so),
            "-lcuda",
            "-lcudadevrt",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to build libtorture_kernels.so:\n{res.stderr[-1500:]}")
        self._torture_so_path = out_so
        return out_so

    # -------------------- Stage S1: compute-sanitizer Zero-Race Gate --------------------
    def build_stage1_sanitizer_commands(
        self, target_cmd: List[str]
    ) -> Dict[str, List[str]]:
        """Construct zero-race compute-sanitizer commands for isolated S1 pool."""
        tool = self.env.get("compute_sanitizer_path") or "compute-sanitizer"
        return {
            mode: [tool, "--tool", mode, "--error-exitcode", "99", *target_cmd]
            for mode in ("memcheck", "racecheck", "synccheck", "initcheck")
        }

    def run_stage1_sanitizer(
        self, genome: ConcurrencyGenome, case: TortureCaseSpec
    ) -> Dict[str, Any]:
        """Execute Stage S1 compute-sanitizer gate (racecheck/synccheck/memcheck/initcheck)."""
        self._require_gpu()
        if not self.env.get("compute_sanitizer_path"):
            return {"passed": True, "skipped": True, "reason": "compute-sanitizer not on PATH"}

        cand_so, shim_so = self.compile_candidate_so(genome)
        torture_so = self.ensure_torture_so()
        spec_path = self.work_dir / f"s1_spec_{case.case_id}.json"
        spec_path.write_text(json.dumps(asdict(case)), encoding="utf-8")
        phase_file = self.work_dir / f"s1_phase_{genome.genome_id()}.txt"

        base_cmd = [
            sys.executable,
            str(self._runtime_dir / "gpu_worker.py"),
            "--mode",
            "torture",
            "--torture-so",
            str(torture_so),
            "--candidate-so",
            str(cand_so),
            "--spec-json",
            str(spec_path),
            "--phase-file",
            str(phase_file),
            "--device-id",
            str(self.device_id),
        ]
        env = self._build_worker_env(genome, shim_so, case.max_connections)
        cmds = self.build_stage1_sanitizer_commands(base_cmd)
        reports: Dict[str, Any] = {}
        all_ok = True
        for tool_name, cmd in cmds.items():
            # Allow 8x timeout budget for 10x-50x compute-sanitizer slowdown
            out = run_isolated_subprocess(
                cmd, env=env, timeout_s=max(30.0, case.timeout_s * 8.0), phase_file=phase_file
            )
            ok = (not out["timed_out"]) and out["returncode"] == 0
            reports[tool_name] = {
                "passed": ok,
                "timed_out": out["timed_out"],
                "returncode": out["returncode"],
                "last_phase": out["last_phase"],
            }
            if not ok:
                all_ok = False
                break
        return {"passed": all_ok, "skipped": False, "tools": reports}

    # -------------------- Stage S2: Real-GPU Watchdog Torture & %globaltimer Perf --------------------
    def _build_worker_env(
        self,
        genome: Optional[ConcurrencyGenome],
        shim_so: Optional[Path],
        max_connections: int,
    ) -> Dict[str, str]:
        env = dict(os.environ)
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = str(max_connections)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")
        if genome is not None and shim_so is not None and self._needs_preload_hook(genome):
            prev = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{shim_so}:{prev}" if prev else str(shim_so)
        return env

    def _execute_torture_worker(
        self,
        *,
        case: TortureCaseSpec,
        genome: Optional[ConcurrencyGenome],
        cand_so: Optional[Path],
        shim_so: Optional[Path],
    ) -> TortureCaseResult:
        torture_so = self.ensure_torture_so()
        tag = genome.genome_id() if genome else "pure_main"
        spec_path = self.work_dir / f"spec_{tag}_{case.case_id}.json"
        phase_file = self.work_dir / f"phase_{tag}_{case.case_id}.txt"
        spec_path.write_text(json.dumps(asdict(case)), encoding="utf-8")

        cmd = [
            sys.executable,
            str(self._runtime_dir / "gpu_worker.py"),
            "--mode",
            "torture",
            "--torture-so",
            str(torture_so),
            "--spec-json",
            str(spec_path),
            "--phase-file",
            str(phase_file),
            "--device-id",
            str(self.device_id),
        ]
        if cand_so is not None:
            cmd.extend(["--candidate-so", str(cand_so)])

        env = self._build_worker_env(genome, shim_so, case.max_connections)
        proc_out = run_isolated_subprocess(
            cmd, env=env, timeout_s=case.timeout_s, phase_file=phase_file
        )
        return self._parse_torture_worker_output(case, proc_out)

    @staticmethod
    def _parse_torture_worker_output(
        case: TortureCaseSpec, proc_out: Dict[str, Any]
    ) -> TortureCaseResult:
        if proc_out["timed_out"]:
            phase = proc_out["last_phase"]
            cause = _PHASE_TO_ROOT_CAUSE.get(phase, f"DEADLOCK_AT_{phase}")
            return TortureCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status="DEADLOCK",
                hang_phase=phase,
                deadlock_cycle=[
                    f"SiliconWorker[{case.case_id}] --[SIGKILL after {case.timeout_s}s timeout]--> HangPhase:{phase}"
                ],
                root_cause_tag=cause,
                details=f"Subprocess hung in phase '{phase}' and was SIGKILLed after {case.timeout_s}s.",
                spec_tags_triggered=["SILICON_VERIFIED"],
            )

        stdout = (proc_out.get("stdout") or "").strip()
        if proc_out["returncode"] != 0 or not stdout:
            return TortureCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status="ERROR",
                hang_phase=proc_out["last_phase"],
                root_cause_tag="SILICON_RUNTIME_CRASH",
                details=_format_subprocess_failure("Worker exited abnormally", proc_out),
                spec_tags_triggered=["SILICON_VERIFIED"],
            )

        try:
            payload = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError as exc:
            return TortureCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status="ERROR",
                hang_phase=proc_out["last_phase"],
                root_cause_tag="SILICON_WORKER_MALFORMED_OUTPUT",
                details=_format_subprocess_failure(f"Invalid worker JSON ({exc})", proc_out),
                spec_tags_triggered=["SILICON_VERIFIED"],
            )
        return TortureCaseResult(
            case_id=case.case_id,
            category=case.category,
            passed=bool(payload.get("passed", False)),
            status=str(payload.get("status", "ERROR")),
            hang_phase=str(payload.get("hang_phase", "")),
            deadlock_cycle=payload.get("deadlock_cycle", []),
            root_cause_tag=str(payload.get("root_cause_tag", "")),
            details=str(payload.get("details", "")),
            host_launches=int(payload.get("host_launches", 0)),
            verified_ticks=int(payload.get("verified_ticks", 0)),
            elapsed_sim_us=float(payload.get("elapsed_sim_us", 0.0)),
            spec_tags_triggered=["SILICON_VERIFIED"],
        )

    def run_pure_main_baseline(self, case: TortureCaseSpec) -> TortureCaseResult:
        self._require_gpu()
        return self._execute_torture_worker(case=case, genome=None, cand_so=None, shim_so=None)

    def run_torture_case(
        self, genome: ConcurrencyGenome, case: TortureCaseSpec
    ) -> TortureCaseResult:
        self._require_gpu()
        cand_so, shim_so = self.compile_candidate_so(genome)
        if self.enable_stage1_sanitizer and case.category == "D1":
            s1 = self.run_stage1_sanitizer(genome, case)
            if not s1["passed"]:
                return TortureCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=False,
                    status="ERROR",
                    hang_phase="STAGE1_COMPUTE_SANITIZER",
                    root_cause_tag="S1_SANITIZER_RACE_OR_MEM_ERROR",
                    details=f"Stage S1 compute-sanitizer gate rejected candidate: {s1}",
                    spec_tags_triggered=["SILICON_SANITIZER"],
                )
        return self._execute_torture_worker(
            case=case, genome=genome, cand_so=cand_so, shim_so=shim_so
        )

    def run_perf_benchmark(
        self, genome: ConcurrencyGenome, seed: int = 42
    ) -> PerfReport:
        self._require_gpu()
        cand_so, shim_so = self.compile_candidate_so(genome)
        torture_so = self.ensure_torture_so()
        phase_file = self.work_dir / f"perf_phase_{genome.genome_id()}.txt"

        cmd = [
            sys.executable,
            str(self._runtime_dir / "gpu_worker.py"),
            "--mode",
            "perf",
            "--torture-so",
            str(torture_so),
            "--candidate-so",
            str(cand_so),
            "--phase-file",
            str(phase_file),
            "--device-id",
            str(self.device_id),
            "--seed",
            str(seed),
        ]
        env = self._build_worker_env(genome, shim_so, max_connections=32)
        proc_out = run_isolated_subprocess(cmd, env=env, timeout_s=60.0, phase_file=phase_file)
        stdout = (proc_out.get("stdout") or "").strip()
        if proc_out["timed_out"] or proc_out["returncode"] != 0 or not stdout:
            raise RuntimeError(_format_subprocess_failure("Real-GPU perf worker failed", proc_out))

        try:
            data = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                _format_subprocess_failure(f"Real-GPU perf worker malformed JSON ({exc})", proc_out)
            ) from exc
        sm_pct = estimate_sm_footprint_pct(genome, self.gpu_profile)
        bottlenecks: List[str] = []
        if data["react_p99_us"] > 15.0:
            bottlenecks.append("HIGH_P99_REACT_LATENCY")
        if data["main_slowdown_p99_pct"] > 8.0:
            bottlenecks.append("HIGH_MAIN_SLOWDOWN")
        if data["host_launch_ratio"] > 0.02:
            bottlenecks.append("HIGH_HOST_LAUNCH_RATIO")
        if sm_pct > 5.0:
            bottlenecks.append("LARGE_SM_FOOTPRINT")

        passed_sla = (
            data["react_p99_us"] <= 25.0
            and data["host_launch_ratio"] <= 0.05
            and data["main_slowdown_p99_pct"] <= 12.0
        )
        return PerfReport(
            passed_sla=passed_sla,
            react_p50_us=float(data["react_p50_us"]),
            react_p99_us=float(data["react_p99_us"]),
            rtt_p50_us=float(data["rtt_p50_us"]),
            rtt_p99_us=float(data["rtt_p99_us"]),
            main_slowdown_p50_pct=float(data["main_slowdown_p50_pct"]),
            main_slowdown_p99_pct=float(data["main_slowdown_p99_pct"]),
            host_launch_ratio=float(data["host_launch_ratio"]),
            host_launches_total=int(data["host_launches_total"]),
            verified_ticks=int(data["verified_ticks"]),
            sm_footprint_pct=sm_pct,
            l2_contention_pct=0.0,
            side_starvation_events=0,
            regime_breakdown={"silicon_ab_paired": data},
            bottleneck_tags=bottlenecks,
        )

    # -------------------- Stage S3: Sim-to-Real Silicon Calibration --------------------
    def calibrate_hardware(self) -> Dict[str, Any]:
        """Measure all [NEEDS_SILICON] hardware parameters directly on physical NVIDIA GPU."""
        self._require_gpu()
        torture_so = self.ensure_torture_so()
        phase_file = self.work_dir / "calibrate_phase.txt"
        cmd = [
            sys.executable,
            str(self._runtime_dir / "gpu_worker.py"),
            "--mode",
            "calibrate",
            "--torture-so",
            str(torture_so),
            "--phase-file",
            str(phase_file),
            "--device-id",
            str(self.device_id),
        ]
        caller_env = {
            k: os.environ.get(k)
            for k in (
                "CUDA_DEVICE_MAX_CONNECTIONS",
                "CUDA_LAUNCH_BLOCKING",
                "CUDA_VISIBLE_DEVICES",
                "CUDA_MPS_PIPE_DIRECTORY",
            )
        }
        # Ensure calibration worker runs with multi-queue Hyper-Q enabled and non-blocking launches
        # so host shell exports (e.g., CUDA_DEVICE_MAX_CONNECTIONS=1) cannot distort diagnostics.
        cal_env = dict(os.environ)
        cal_env["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
        cal_env.pop("CUDA_LAUNCH_BLOCKING", None)

        out = run_isolated_subprocess(cmd, env=cal_env, timeout_s=30.0, phase_file=phase_file)
        stdout = (out.get("stdout") or "").strip()
        if out["timed_out"] or out["returncode"] != 0 or not stdout:
            raise RuntimeError(_format_subprocess_failure("Silicon calibration failed", out))
        try:
            cal = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                _format_subprocess_failure(f"Silicon calibration malformed JSON ({exc})", out)
            ) from exc

        cal["caller_env"] = caller_env
        cal["profile_selected"] = self.gpu_profile.name
        cal["profile_arch"] = self.gpu_profile.arch

        # Detect architecture / SM-count mismatch between selected --gpu profile and real silicon
        cc_str = str(cal.get("compute_capability", "0.0"))
        try:
            cc_major, cc_minor = (int(x) for x in cc_str.split(".", 1))
        except Exception:
            cc_major, cc_minor = 0, 0
        actual_arch = f"sm_{cc_major}{cc_minor}" if cc_major > 0 else "unknown"
        cal["detected_arch"] = actual_arch
        if actual_arch != "unknown" and actual_arch != self.gpu_profile.arch:
            recommended = (
                "hopper_h20"
                if (cc_major == 9 and int(cal.get("total_sms", 0)) == 78)
                else ("hopper_h100" if cc_major == 9 else self.gpu_profile.name)
            )
            cal["profile_mismatch_warning"] = (
                f"Selected profile '{self.gpu_profile.name}' targets {self.gpu_profile.arch} "
                f"(total_sms={self.gpu_profile.total_sms}), but detected silicon is {actual_arch} "
                f"(total_sms={cal.get('total_sms')}). Consider re-running with `--gpu {recommended}`."
            )
            cal["recommended_profile"] = recommended

        # Empirical probe #1: Does cudaDeviceSynchronize() block a Green Context resident kernel?
        if cal.get("supports_green_ctx"):
            probe_side_sms = (
                8 if cc_major >= 9 else max(2, int(self.gpu_profile.green_ctx_min_sms))
            )
            probe_g = ConcurrencyGenome(
                name="cal_green_ctx_sync_probe",
                paradigm="P2_green_ctx",
                side_threads=1,
                side_regs_per_thread=16,
                side_smem_bytes=0,
                side_stream_flags="non_blocking",
                side_stream_priority="high",
                sm_partition_mode="green_ctx_complementary",
                green_ctx_side_sms=probe_side_sms,
                hw_queue_isolation="green_ctx_queue",
                sync_yield_hook=False,
                sm_count_hook=True,
                ready_handshake=True,
            )
            probe_case = TortureCaseSpec(
                case_id="CAL_green_ctx_device_sync",
                category="D3",
                description="Empirical probe: does cudaDeviceSynchronize block Green Context?",
                inject_device_sync=True,
                num_ticks=5,
                timeout_s=2.5,
            )
            try:
                res = self.run_torture_case(probe_g, probe_case)
                if res.passed:
                    cal["green_ctx_blocks_device_sync"] = 0
                elif res.status == "DEADLOCK" and res.hang_phase == "DEVICE_SYNC_OR_CUDA_FREE":
                    cal["green_ctx_blocks_device_sync"] = 1
                else:
                    cal["green_ctx_blocks_device_sync"] = -1
                cal["green_ctx_sync_probe_status"] = res.status
                cal["green_ctx_sync_probe_phase"] = res.hang_phase
                cal["green_ctx_sync_probe_details"] = res.details
            except Exception as exc:
                cal["green_ctx_blocks_device_sync"] = -1
                cal["green_ctx_sync_probe_status"] = "PROBE_ERROR"
                cal["green_ctx_sync_probe_error"] = str(exc)

        cal["gpu_name"] = self.env["gpu_name"]
        cal["tag"] = "SILICON_CALIBRATED"
        return cal
