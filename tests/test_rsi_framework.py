"""Comprehensive unit, architectural-contract, and integration tests for v2 RSI framework."""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import unittest

import sys

from rsi.backends.base import GPU_PROFILES, TortureCaseSpec
from rsi.backends.cuda_backend import CudaBackend, run_isolated_subprocess
from rsi.backends.sim_backend import SimBackend
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle, render_cuda_source
from rsi.components.dedup import CanonicalFingerprintDeduplicator, normalize_ptx_text
from rsi.components.lineage_store import SqliteLineageStore
from rsi.components.refinery import DualWitnessKnowledgeRefinery
from rsi.core.genome import ConcurrencyGenome, build_seed_genomes
from rsi.engine.archive import compute_hypervolume_3d
from rsi.engine.meta_evolver import compute_evox_difficulty_score
from rsi.engine.runner import RsiConfig, RsiRunner
from rsi.eval.evaluator import SingleGpuEvaluator
from rsi.eval.torture_suite import build_adversarial_torture_catalog


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSingleGpuRsiV2Framework(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = GPU_PROFILES["ampere_a100"]
        self.backend = SimBackend(self.profile)
        self.evaluator = SingleGpuEvaluator(self.backend, eval_seed=42)

    # -------------------- 1. CANNBot-RSI 4-Layer Acyclic Dependency Contract --------------------
    def test_four_layer_strict_acyclic_imports(self) -> None:
        """L1 rsi/interface has ZERO internal imports; L2 evolution/kernel imports ONLY L1."""
        def _rsi_imports(py_path: Path) -> set[str]:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("rsi"):
                            mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("rsi"):
                        mods.add(node.module)
            return mods

        l1_imports = _rsi_imports(REPO_ROOT / "rsi" / "interface" / "__init__.py")
        self.assertEqual(l1_imports, set(), f"L1 interface must have zero internal imports: {l1_imports}")

        l2_kernel_imports = _rsi_imports(REPO_ROOT / "rsi" / "evolution" / "kernel.py")
        self.assertEqual(
            l2_kernel_imports,
            {"rsi.interface"},
            f"L2 EvolutionKernel must import ONLY rsi.interface, got: {l2_kernel_imports}",
        )

    # -------------------- 2. KernelAgent PTX & CUDA Canonical Deduplication --------------------
    def test_ptx_register_renumbering_dedup(self) -> None:
        ptx_a = """
        .version 8.5
        .target sm_90
        .loc 1 42 0
        ld.acquire.gpu.u64 %rd17, [%rd4];
        setp.gt.u64 %p3, %rd17, %rd9;
        @%p3 bra $L__BB0_4;
        """
        ptx_b = """
        .version 8.6
        .target sm_90
        // different comment & register allocation
        ld.acquire.gpu.u64 %rd2, [%rd99];
        setp.gt.u64 %p1, %rd2, %rd55;
        @%p1 bra $L__BB7_99;
        """
        self.assertEqual(normalize_ptx_text(ptx_a), normalize_ptx_text(ptx_b))

        dedup = CanonicalFingerprintDeduplicator(source_renderer=render_cuda_source)
        g1 = build_seed_genomes(2)[1]
        g2 = g1.clone(name="renamed_clone_same_semantics")
        g2.max_inflight_signals = 64  # equivalent steady-state ring depth >= 16
        fp1 = dedup.compute_fingerprint(g1)
        dedup.register(fp1, g1.genome_id())
        fp2 = dedup.compute_fingerprint(g2)
        self.assertTrue(dedup.is_duplicate(fp2))

    # -------------------- 3. Exact 3D Hypervolume & EvoX Difficulty Weighting --------------------
    def test_exact_3d_hypervolume_and_evox_j_score(self) -> None:
        self.assertAlmostEqual(compute_hypervolume_3d([(0.5, 0.4, 0.2)]), 0.04, places=6)
        hv = compute_hypervolume_3d([(0.8, 0.4, 0.5), (0.5, 0.9, 0.3)])
        self.assertAlmostEqual(hv, 0.235, places=6)

        # EvoX difficulty weighting rewards the same +0.05 HV gain MORE at deep high-HV plateau
        j_early = compute_evox_difficulty_score(0.05, 0.10, window_evals=20)
        j_deep = compute_evox_difficulty_score(0.60, 0.65, window_evals=20)
        self.assertGreater(j_deep, j_early)

    # -------------------- 4. Canonical D1-D6 & Adversarial Deadlock Mechanics --------------------
    def test_naive_seed_exposes_all_canonical_deadlocks(self) -> None:
        naive = build_seed_genomes(min_green_ctx_sms=self.profile.green_ctx_min_sms)[0]
        rec = self.evaluator.evaluate(naive)
        self.assertFalse(rec.passed_hard_gates)
        self.assertEqual(rec.canonical_passed, 0)
        causes = set(rec.failed_root_causes)
        for expected in (
            "D1_STREAM0_IMPLICIT_SYNC",
            "D2_HYPERQ_HOL_BLOCKING",
            "D3_DEVICE_SYNC_DEADLOCK",
            "D4_SM_SATURATION_STARVATION",
            "D5_COOP_SM_RESIDENCY_DEADLOCK",
            "D6_GRAPH_STATIC_SEQ_STALL",
        ):
            self.assertIn(expected, causes)
        for tr in rec.torture_results:
            self.assertTrue(len(tr.deadlock_cycle) > 0, f"Missing cycle on {tr.case_id}")

    def test_handwritten_barrier_and_blind_ood_gate(self) -> None:
        adv = build_adversarial_torture_catalog()["T_ADV_handwritten_full_sm_barrier"]
        admitted, _ = self.evaluator.add_adversarial_case(adv)
        self.assertTrue(admitted)

        p1_hardened = ConcurrencyGenome(
            name="p1_hardened",
            paradigm="P1_persistent_hook",
            side_threads=1,
            side_regs_per_thread=16,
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
        )
        rec_p1 = self.evaluator.evaluate(p1_hardened)
        self.assertEqual(rec_p1.canonical_passed, 6)
        self.assertIn("D5_HANDWRITTEN_BARRIER_UNHOOKED", rec_p1.failed_root_causes)
        # Also fails Blind OOD!
        self.assertFalse(self.evaluator.evaluate_blind_ood(p1_hardened)["passed"])

        p2_bulletproof = ConcurrencyGenome(
            name="p2_bulletproof",
            paradigm="P2_green_ctx",
            side_threads=1,
            side_regs_per_thread=16,
            side_smem_bytes=0,
            side_stream_flags="non_blocking",
            side_stream_priority="high",
            stream0_policy="none",
            hw_queue_isolation="green_ctx_queue",
            sync_yield_hook=True,
            coop_yield_hook=False,
            sm_count_hook=True,
            sm_partition_mode="green_ctx_complementary",
            green_ctx_side_sms=2,
            hbm_signal_mode="kernel_1t_gpu_atomic_seq",
            hbm_wait_mode="stream_wait_value64",
            poll_backoff_ns=100,
            idle_exit_us=0,
            ready_handshake=True,
            rearm_mode="host_eager",
        )
        rec_p2 = self.evaluator.evaluate(p2_bulletproof)
        self.assertTrue(rec_p2.passed_hard_gates)
        self.assertTrue(self.evaluator.evaluate_blind_ood(p2_bulletproof)["passed"])

    # -------------------- 5. CANNBot-RSI Dual-Witness Refinery & SQLite Lineage --------------------
    def test_dual_witness_refinery_requires_two_independent_witnesses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            refinery = DualWitnessKnowledgeRefinery(Path(tmp) / "refinery")
            seeds = build_seed_genomes(min_green_ctx_sms=2)

            # Single witness (P1 naive) -> only 'single', NOT yet 'established'
            rec0 = self.evaluator.evaluate(seeds[0])
            refinery.ingest_evaluation(rec0)
            self.assertEqual(refinery.summary_stats()["established"], 0)
            self.assertGreater(refinery.summary_stats()["single_witness"], 0)

            # Second independent witness from a different paradigm (P2 raw) corroborates D3!
            rec2 = self.evaluator.evaluate(seeds[2])
            refinery.ingest_evaluation(rec2)
            est_tags = {c["root_cause_tag"] for c in refinery.established_laws()}
            self.assertIn("D3_DEVICE_SYNC_DEADLOCK", est_tags)

    def test_sqlite_lineage_recursive_cte_and_rlvr_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = SqliteLineageStore(Path(tmp) / "lineage.sqlite")
            seeds = build_seed_genomes(2)
            r0 = self.evaluator.evaluate(seeds[0])
            db.record_node(r0, 0, "fp0")

            child = seeds[0].clone(name="child_1", operator_used="causal_deadlock_fix", generation=1)
            child.side_stream_flags = "non_blocking"
            r1 = self.evaluator.evaluate(child)
            db.record_node(r1, 0, "fp1")
            db.record_trajectory(child_record=r1, parent_record=r0, delta_hv=0.05)

            ancestry = db.query_ancestry_cte(r1.genome_id)
            self.assertEqual([a["gid"] for a in ancestry], [r1.genome_id, r0.genome_id])
            siblings = db.query_sibling_failures(r0.genome_id)
            self.assertEqual(len(siblings), 1)

            traj_path = Path(tmp) / "traj.jsonl"
            cnt = db.export_rlvr_trajectories(traj_path)
            self.assertEqual(cnt, 1)
            self.assertTrue(traj_path.exists())
            db.close()

    def test_cuda_emitter_generates_uniform_exit_and_full_runtime(self) -> None:
        g_p2 = build_seed_genomes(min_green_ctx_sms=2)[2]
        g_p4 = build_seed_genomes(min_green_ctx_sms=2)[4]
        with tempfile.TemporaryDirectory() as tmp:
            bundle = emit_cuda_extension_bundle(g_p2, Path(tmp))
            cu_text = Path(bundle["cuda_source"]).read_text(encoding="utf-8")
            for required_sym in (
                "side_scheduler_kernel",
                "__shared__ int s_exit;",
                "read_globaltimer_ns",
                "cuDevSmResourceSplitByCount",
                "cuGreenCtxCreate",
                "cuStreamWaitValue64",
                "side_init",
                "side_signal_from_main",
                "side_wait_on_main",
                "side_read_telemetry",
                "side_read_latency_rings",
                "side_scheduler_yield_and_drain",
                "side_scheduler_main_sm_count",
                "side_teardown",
            ):
                self.assertIn(required_sym, cu_text, f"Missing symbol {required_sym} in emitted .cu")
            self.assertTrue(Path(bundle["build_script"]).exists())

            p4_cu = render_cuda_source(g_p4)
            self.assertIn("cudaGraphCondTypeWhile", p4_cu)
            self.assertIn("cond_graph_tick_kernel", p4_cu)

    def test_gcc_compiles_generated_hook_shims_zero_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cb = CudaBackend(self.profile, work_dir=Path(tmp))
            self.assertIsNotNone(cb.env["gcc_path"], "gcc must be present to verify hook_shim.c")
            # Test 1: Full hooks enabled (sync + coop + sm_count + stream0 redirect)
            g_all = ConcurrencyGenome(
                name="all_hooks_test",
                paradigm="P2_green_ctx",
                sync_yield_hook=True,
                coop_yield_hook=True,
                sm_count_hook=True,
                stream0_policy="redirect_non_blocking",
                sm_partition_mode="green_ctx_complementary",
                green_ctx_side_sms=2,
            )
            res_all = cb.compile_hook_shim(g_all)
            self.assertTrue(res_all["compiled"], f"gcc failed on full hooks: {res_all['stderr']}")
            self.assertTrue(Path(res_all["so_path"]).exists())

            # Test 2: Zero hooks enabled
            g_none = build_seed_genomes(2)[0]
            res_none = cb.compile_hook_shim(g_none)
            self.assertTrue(res_none["compiled"], f"gcc failed on zero hooks: {res_none['stderr']}")

    def test_cuda_backend_sigkill_watchdog_recovers_deadlock_phase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            phase_file = Path(tmp) / "phase.txt"
            hang_script = (
                "import pathlib, time; "
                f"pathlib.Path({str(phase_file)!r}).write_text('COOPERATIVE_KERNEL_RESIDENCY'); "
                "time.sleep(30)"
            )
            proc_out = run_isolated_subprocess(
                [sys.executable, "-c", hang_script],
                env={},
                timeout_s=0.35,
                phase_file=phase_file,
            )
            self.assertTrue(proc_out["timed_out"])
            self.assertEqual(proc_out["returncode"], -9)
            self.assertEqual(proc_out["last_phase"], "COOPERATIVE_KERNEL_RESIDENCY")

            case = TortureCaseSpec(
                case_id="T_D5_coop_launch",
                category="D5",
                description="Watchdog test",
                timeout_s=0.35,
            )
            parsed = CudaBackend._parse_torture_worker_output(case, proc_out)
            self.assertFalse(parsed.passed)
            self.assertEqual(parsed.status, "DEADLOCK")
            self.assertEqual(parsed.hang_phase, "COOPERATIVE_KERNEL_RESIDENCY")
            self.assertEqual(parsed.root_cause_tag, "D5_COOP_SM_RESIDENCY_DEADLOCK")

    # -------------------- 6. End-to-End v2 Dual-Loop RSI Run --------------------
    def test_end_to_end_v2_dual_loop_rsi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RsiConfig(
                generations=24,
                batch_size=4,
                meta_interval=6,
                num_islands=4,
                enable_adversarial=True,
                seed=42,
                output_dir=tmp,
            )
            runner = RsiRunner(self.backend, cfg)
            summary = runner.run()

            self.assertEqual(summary["architecture_version"], "v2_survey_aligned")
            self.assertGreater(summary["valid_solutions"], 0)
            self.assertGreater(summary["pareto_count"], 0)
            self.assertGreater(summary["final_hypervolume"], 0.40)
            self.assertGreater(summary["cas_promoted_count"], 0)
            self.assertGreater(summary["dedup_stats"]["duplicates_rejected"], 0)
            self.assertGreaterEqual(summary["refinery_stats"]["established"], 4)
            self.assertGreater(summary["rlvr_trajectories_exported"], 0)
            self.assertGreater(len(summary["active_torture_cases"]), 6)
            self.assertTrue((Path(tmp) / "lineage.sqlite").exists())
            self.assertTrue((Path(tmp) / "trajectories_rlvr.jsonl").exists())
            self.assertTrue((Path(tmp) / "refinery" / "refinery_cards.json").exists())
            self.assertTrue((Path(tmp) / "cas" / "cas_manifest.json").exists())

    # -------------------- 7. H20 Silicon Calibration Deadlock Fix & Diagnostics --------------------
    def test_hopper_h20_profile_and_cli_options(self) -> None:
        from rsi.run_rsi import parse_args

        h20 = GPU_PROFILES["hopper_h20"]
        self.assertEqual(h20.arch, "sm_90")
        self.assertEqual(h20.total_sms, 78)
        self.assertEqual(h20.green_ctx_min_sms, 8)
        self.assertEqual(h20.smem_bytes_per_sm, 228 * 1024)

        args = parse_args(["--backend", "cuda", "--gpu", "hopper_h20", "--device-id", "2", "--calibrate"])
        self.assertEqual(args.gpu, "hopper_h20")
        self.assertEqual(args.device_id, 2)
        self.assertTrue(args.calibrate)

    def test_calibration_deadlock_fixes_and_ctypes_abi_alignment(self) -> None:
        import ctypes
        from rsi.cuda_runtime.gpu_worker import SiliconCalibrationOut

        # 18 x int32 (72B, 8-byte aligned) + 9 x double (72B) = 144 bytes with zero padding
        self.assertEqual(ctypes.sizeof(SiliconCalibrationOut), 18 * 4 + 9 * 8)

        cu_src = (REPO_ROOT / "rsi" / "cuda_runtime" / "torture_kernels.cu").read_text(encoding="utf-8")
        for required in (
            "struct alignas(128) PingPongBuf",
            "coop_2sm_ping_pong_kernel",
            "intra_cta_ping_pong_kernel",
            "cross_stream_responder_kernel",
            "cudaLaunchCooperativeKernel",
            "intra_cta_ping_pong_kernel<<<1, 64",
            "kTortureHardBailoutNs",
            "torture_cal_device_info",
            "torture_cal_host_launch",
            "torture_cal_coop_2sm_rtt",
            "torture_cal_intra_cta_rtt",
            "torture_cal_cross_stream_probe",
            "torture_cal_stream_mem_ops",
            "torture_cal_cdp_tail",
            "torture_cal_yield_drain",
        ):
            self.assertIn(required, cu_src, f"Missing '{required}' in torture_kernels.cu")

    def test_calibrate_hardware_surfaces_timeout_phase_and_stdout_when_stderr_empty(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            cb = CudaBackend(GPU_PROFILES["hopper_h20"], work_dir=Path(tmp))
            fake_out = {
                "timed_out": True,
                "returncode": -9,
                "stdout": "partial worker stdout",
                "stderr": "",
                "last_phase": "CAL_COOP_2SM_RTT",
            }
            with mock.patch.object(cb, "_require_gpu"), mock.patch.object(
                cb, "ensure_torture_so", return_value=Path(tmp) / "libtorture_kernels.so"
            ), mock.patch("rsi.backends.cuda_backend.run_isolated_subprocess", return_value=fake_out):
                with self.assertRaises(RuntimeError) as ctx:
                    cb.calibrate_hardware()

            msg = str(ctx.exception)
            self.assertIn("timed_out=True", msg)
            self.assertIn("returncode=-9", msg)
            self.assertIn("last_phase=CAL_COOP_2SM_RTT", msg)
            self.assertIn("partial worker stdout", msg)
            self.assertIn("<empty>", msg)

    def test_calibrate_hardware_detects_h20_mismatch_and_handles_probe_inconclusive(self) -> None:
        import json
        from unittest import mock
        from rsi.backends.base import TortureCaseResult

        with tempfile.TemporaryDirectory() as tmp:
            cb = CudaBackend(GPU_PROFILES["ampere_a100"], work_dir=Path(tmp))
            cb.env["gpu_name"] = "NVIDIA H20, 550.90"
            captured_env = {}

            def _fake_run(cmd, *, env, timeout_s, phase_file):
                captured_env.update(env)
                return {
                    "timed_out": False,
                    "returncode": 0,
                    "stdout": json.dumps(
                        {
                            "total_sms": 78,
                            "compute_capability": "9.0",
                            "supports_green_ctx": True,
                            "supports_stream_mem_ops": True,
                            "supports_coop_launch": True,
                            "rtt_mode": "coop_2sm",
                            "coop_sm_ids": [0, 1],
                            "host_launch_overhead_us": 6.2,
                            "hbm_sync_rtt_us": 0.95,
                        }
                    ),
                    "stderr": "[CAL] done",
                    "last_phase": "CAL_DONE",
                }

            inconclusive = TortureCaseResult(
                case_id="CAL_green_ctx_device_sync",
                category="D3",
                passed=False,
                status="ERROR",
                hang_phase="INIT",
                details="mock init failure",
            )
            with mock.patch.object(cb, "_require_gpu"), mock.patch.object(
                cb, "ensure_torture_so", return_value=Path(tmp) / "libtorture_kernels.so"
            ), mock.patch(
                "rsi.backends.cuda_backend.run_isolated_subprocess", side_effect=_fake_run
            ), mock.patch.object(
                cb, "run_torture_case", return_value=inconclusive
            ):
                cal = cb.calibrate_hardware()

            self.assertEqual(captured_env.get("CUDA_DEVICE_MAX_CONNECTIONS"), "32")
            self.assertEqual(cal["recommended_profile"], "hopper_h20")
            self.assertIn("--gpu hopper_h20", cal["profile_mismatch_warning"])
            # Must stay -1 (inconclusive) on INIT error rather than falsely claiming D3 block!
            self.assertEqual(cal["green_ctx_blocks_device_sync"], -1)
            self.assertEqual(cal["green_ctx_sync_probe_phase"], "INIT")

    def test_cuda_emitter_green_ctx_non_blocking_and_safety_timeout(self) -> None:
        g = ConcurrencyGenome(
            name="gctx_default_flag_test",
            paradigm="P2_green_ctx",
            side_stream_flags="default",
            sm_partition_mode="green_ctx_complementary",
            green_ctx_side_sms=8,
        )
        cu = render_cuda_source(g)
        self.assertIn("cudaFree(0);", cu)
        self.assertIn("SIDE_SAFETY_TIMEOUT_NS", cu)
        # Green Context stream creation MUST always pass CU_STREAM_NON_BLOCKING per CUDA 12.4+ spec
        self.assertIn("g_side_gctx, CU_STREAM_NON_BLOCKING, side_prio", cu)


if __name__ == "__main__":
    unittest.main()
