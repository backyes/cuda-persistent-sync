"""CLI entry point (L4) for the Survey-Aligned v2 single-GPU dual-backend RSI framework.

Examples:
    # Run full v2 dual-loop RSI on CPU semantic simulator (A100 or H100 profile):
    python3 -m rsi.run_rsi --backend sim --gpu ampere_a100 --generations 40 --meta-interval 8

    # Cross-session warm-start sharing a persistent SQLite lineage database:
    python3 -m rsi.run_rsi --backend sim --gpu hopper_h100 --shared-lineage-db outputs/shared_lineage.sqlite

    # Probe real GPU environment & S0-S3 silicon calibration when GPU is attached:
    python3 -m rsi.run_rsi --backend cuda --gpu hopper_h20 --calibrate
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
        description="Single-GPU Main+Side Concurrency Dual-Backend RSI Framework (v2)"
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
    p.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="CUDA device index when using `--backend cuda` (default: 0).",
    )
    p.add_argument("--generations", type=int, default=32, help="Inner-loop RSI generations.")
    p.add_argument("--batch-size", type=int, default=5, help="Candidates proposed per generation.")
    p.add_argument("--islands", type=int, default=4, help="Initial AdaEvolve multi-island count.")
    p.add_argument(
        "--meta-interval",
        type=int,
        default=8,
        help="Trigger Outer Meta-RSI every N generations (0 to disable).",
    )
    p.add_argument(
        "--no-adversarial",
        action="store_true",
        help="Disable RQGM Red-Team adversarial torture co-evolution.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    p.add_argument(
        "--output-dir",
        default="outputs/rsi_run",
        help="Directory for archive.json, lineage.sqlite, refinery/, cas/, and rsi_report.md.",
    )
    p.add_argument(
        "--shared-lineage-db",
        default=None,
        help="Optional path to a shared SQLite lineage DB for cross-session warm-start reuse.",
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
        backend = CudaBackend(profile, device_id=args.device_id)
        if args.calibrate:
            print(json.dumps(backend.calibrate_hardware(), indent=2))
            return 0
        if not (env["has_gpu"] and env["nvcc_path"] and env["gcc_path"]):
            print(
                f"[ERROR] Real GPU + nvcc + gcc environment unavailable ({env}). Re-run with `--backend sim`.",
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
        num_islands=args.islands,
        seed=args.seed,
        output_dir=args.output_dir,
        shared_lineage_db=args.shared_lineage_db,
    )
    runner = RsiRunner(backend, cfg)
    summary = runner.run()

    d = summary["dedup_stats"]
    r = summary["refinery_stats"]
    print(
        f"[RSI v2 COMPLETE] backend={summary['backend']} gpu={summary['gpu_profile']} "
        f"eval={summary['total_evaluated']} valid={summary['valid_solutions']} "
        f"pareto={summary['pareto_count']} HV={summary['final_hypervolume']:.4f} "
        f"dedup_saved={d['duplicates_rejected']}/{d['total_checked']} "
        f"refinery(est={r['established']},rev={r['revoked']}) "
        f"cas_promoted={summary['cas_promoted_count']} rlvr_traj={summary['rlvr_trajectories_exported']}"
    )
    print(f"Report written to: {summary['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
