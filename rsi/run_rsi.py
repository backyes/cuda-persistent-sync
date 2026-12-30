"""CLI entry point for the single-GPU multi-kernel concurrency RSI framework.

Examples:
    # Run full dual-loop RSI on CPU semantic simulator (H100 or A100 profile):
    python3 -m rsi.run_rsi --backend sim --gpu ampere_a100 --generations 35 --meta-interval 8

    # Probe real GPU environment or switch to silicon backend when GPU is attached:
    python3 -m rsi.run_rsi --backend cuda --gpu hopper_h100 --calibrate
"""

from __future__ import annotations

import argparse
import json
import sys

from rsi.backends.base import GPU_PROFILES
from rsi.backends.cuda_backend import CudaBackend, detect_cuda_environment
from rsi.backends.sim_backend import SimBackend
from rsi.engine.runner import RsiConfig, RsiRunner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single-GPU Main+Side Concurrency Dual-Backend RSI Framework"
    )
    p.add_argument(
        "--backend",
        choices=["sim", "cuda"],
        default="sim",
        help="Execution backend: 'sim' (CPU semantic + Wait-For Graph) or 'cuda' (real GPU).",
    )
    p.add_argument(
        "--gpu",
        choices=list(GPU_PROFILES.keys()),
        default="ampere_a100",
        help="Target GPU hardware profile.",
    )
    p.add_argument("--generations", type=int, default=32, help="Inner-loop RSI generations.")
    p.add_argument("--batch-size", type=int, default=4, help="Candidates proposed per generation.")
    p.add_argument(
        "--meta-interval",
        type=int,
        default=8,
        help="Trigger Outer Meta-RSI every N generations (0 to disable).",
    )
    p.add_argument(
        "--no-adversarial",
        action="store_true",
        help="Disable Meta-RSI adversarial torture test co-evolution.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    p.add_argument(
        "--output-dir",
        default="outputs/rsi_run",
        help="Directory for archive.json, rsi_report.md, laws, and emitted Pareto CUDA C++ files.",
    )
    p.add_argument(
        "--calibrate",
        action="store_true",
        help="Run Sim-to-Real hardware calibration probe (requires --backend cuda on GPU host).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profile = GPU_PROFILES[args.gpu]

    if args.backend == "cuda":
        env = detect_cuda_environment()
        backend = CudaBackend(profile)
        if args.calibrate:
            print(json.dumps(backend.calibrate_hardware(), indent=2))
            return 0
        if not (env["has_gpu"] and env["has_torch_cuda"] and env["nvcc_path"]):
            print(
                f"[ERROR] Real GPU environment unavailable ({env}). Re-run with `--backend sim`.",
                file=sys.stderr,
            )
            return 2
    else:
        backend = SimBackend(profile)

    cfg = RsiConfig(
        generations=args.generations,
        batch_size=args.batch_size,
        meta_interval=args.meta_interval,
        enable_adversarial=not args.no_adversarial,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    runner = RsiRunner(backend, cfg)
    summary = runner.run()

    print(
        f"[RSI COMPLETE] backend={summary['backend']} gpu={summary['gpu_profile']} "
        f"evaluated={summary['total_evaluated']} valid={summary['valid_solutions']} "
        f"pareto={summary['pareto_count']} HV={summary['final_hypervolume']:.4f} "
        f"laws={summary['laws_distilled']}"
    )
    print(f"Report written to: {summary['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
