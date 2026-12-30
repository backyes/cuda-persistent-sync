"""Unit & integration tests for the single-GPU dual-backend RSI framework."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rsi.backends.base import GPU_PROFILES
from rsi.backends.sim_backend import SimBackend
from rsi.codegen.cuda_emitter import emit_cuda_extension_bundle
from rsi.core.genome import ConcurrencyGenome, build_seed_genomes
from rsi.engine.archive import compute_hypervolume_3d
from rsi.engine.runner import RsiConfig, RsiRunner
from rsi.eval.evaluator import SingleGpuEvaluator
from rsi.eval.torture_suite import build_adversarial_torture_catalog


class TestSingleGpuRsiFramework(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = GPU_PROFILES["ampere_a100"]
        self.backend = SimBackend(self.profile)
        self.evaluator = SingleGpuEvaluator(self.backend, eval_seed=42)

    def test_exact_3d_hypervolume(self) -> None:
        # Single box [0, 0.5] x [0, 0.4] x [0, 0.2] => volume 0.04
        self.assertAlmostEqual(compute_hypervolume_3d([(0.5, 0.4, 0.2)]), 0.04, places=6)
        # Two overlapping boxes:
        # A=(0.8, 0.4, 0.5) vol=0.16, B=(0.5, 0.9, 0.3) vol=0.135
        # Intersection=(0.5, 0.4, 0.3) vol=0.06 => union = 0.16 + 0.135 - 0.06 = 0.235
        hv = compute_hypervolume_3d([(0.8, 0.4, 0.5), (0.5, 0.9, 0.3)])
        self.assertAlmostEqual(hv, 0.235, places=6)

    def test_naive_seed_exposes_all_canonical_deadlocks(self) -> None:
        naive = build_seed_genomes(min_green_ctx_sms=self.profile.green_ctx_min_sms)[0]
        rec = self.evaluator.evaluate(naive)
        self.assertFalse(rec.passed_hard_gates)
        self.assertEqual(rec.canonical_passed, 0)
        causes = set(rec.failed_root_causes)
        self.assertIn("D1_STREAM0_IMPLICIT_SYNC", causes)
        self.assertIn("D2_HYPERQ_HOL_BLOCKING", causes)
        self.assertIn("D3_DEVICE_SYNC_DEADLOCK", causes)
        self.assertIn("D4_SM_SATURATION_STARVATION", causes)
        self.assertIn("D5_COOP_SM_RESIDENCY_DEADLOCK", causes)
        self.assertIn("D6_GRAPH_STATIC_SEQ_STALL", causes)
        # Verify mechanistic Wait-For Graph cycles are non-empty
        for tr in rec.torture_results:
            self.assertFalse(tr.passed)
            self.assertTrue(len(tr.deadlock_cycle) > 0, f"Missing cycle on {tr.case_id}")

    def test_green_ctx_without_sm_count_hook_fails_d5(self) -> None:
        seed_p2 = build_seed_genomes(min_green_ctx_sms=self.profile.green_ctx_min_sms)[2]
        rec = self.evaluator.evaluate(seed_p2)
        self.assertIn("D5_COOP_SM_COUNT_MISMATCH", rec.failed_root_causes)

    def test_handwritten_barrier_exposes_p1_but_passes_bulletproof_p2(self) -> None:
        adv = build_adversarial_torture_catalog()["T_ADV_handwritten_full_sm_barrier"]
        admitted, _ = self.evaluator.add_adversarial_case(adv)
        self.assertTrue(admitted)

        # P1 with full hooks (no Green Context) passes D1-D6, but gets exposed by unhooked hand-written barrier!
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
        self.assertFalse(rec_p1.all_torture_passed)
        self.assertIn("D5_HANDWRITTEN_BARRIER_UNHOOKED", rec_p1.failed_root_causes)

        # P2 with complementary Green Context + SM-count hook + Sync-Yield hook passes EVERYTHING!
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
        self.assertTrue(rec_p2.all_torture_passed, f"Unexpected failures: {rec_p2.failed_root_causes}")
        self.assertTrue(rec_p2.passed_hard_gates)
        self.assertIsNotNone(rec_p2.perf)
        assert rec_p2.perf is not None
        self.assertLess(rec_p2.perf.react_p99_us, 5.0)
        self.assertLess(rec_p2.perf.host_launch_ratio, 0.02)

    def test_cuda_emitter_generates_bundle(self) -> None:
        g = build_seed_genomes(min_green_ctx_sms=2)[2]
        with tempfile.TemporaryDirectory() as tmp:
            bundle = emit_cuda_extension_bundle(g, Path(tmp))
            cu_text = Path(bundle["cuda_source"]).read_text(encoding="utf-8")
            self.assertIn("side_scheduler_kernel", cu_text)
            self.assertIn("read_globaltimer_ns", cu_text)
            self.assertIn("atomicAdd", cu_text)

    def test_end_to_end_dual_loop_rsi_evolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RsiConfig(
                generations=24,
                batch_size=4,
                meta_interval=6,
                enable_adversarial=True,
                seed=42,
                output_dir=tmp,
            )
            runner = RsiRunner(self.backend, cfg)
            summary = runner.run()

            self.assertGreater(summary["valid_solutions"], 0)
            self.assertGreater(summary["pareto_count"], 0)
            self.assertGreater(summary["final_hypervolume"], 0.35)
            self.assertGreaterEqual(summary["laws_distilled"], 5)
            # Confirm Meta-RSI injected adversarial tests beyond canonical 6
            self.assertGreater(len(summary["active_torture_cases"]), 6)
            self.assertTrue(Path(summary["report_path"]).exists())
            self.assertTrue((Path(tmp) / "single_gpu_deadlock_laws.json").exists())
            self.assertGreater(len(summary["emitted_bundles"]), 0)


if __name__ == "__main__":
    unittest.main()
