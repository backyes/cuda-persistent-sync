"""Canonical D1-D6 single-GPU deadlock torture suite + adversarial co-evolution catalog."""

from __future__ import annotations

from typing import Dict, List

from rsi.backends.base import TortureCaseSpec


def build_canonical_torture_suite() -> List[TortureCaseSpec]:
    """Return the 6 canonical single-GPU deadlock torture tests (D1..D6)."""
    return [
        TortureCaseSpec(
            case_id="T_D1_stream0",
            category="D1",
            description="Main model runs on Legacy Default Stream 0 with continuous HBM handshakes.",
            main_uses_stream0=True,
            max_connections=32,
            num_ticks=300,
            origin="canonical",
        ),
        TortureCaseSpec(
            case_id="T_D2_max_conn_1",
            category="D2",
            description="Single hardware work queue (CUDA_DEVICE_MAX_CONNECTIONS=1) bidirectional HBM sync.",
            main_uses_stream0=False,
            max_connections=1,
            num_ticks=200,
            origin="canonical",
        ),
        TortureCaseSpec(
            case_id="T_D3_sync_and_free",
            category="D3",
            description="Random torch.cuda.synchronize() + cudaFree() / empty_cache() mid-execution.",
            main_uses_stream0=False,
            max_connections=32,
            inject_device_sync=True,
            inject_cuda_free=True,
            num_ticks=200,
            origin="canonical",
        ),
        TortureCaseSpec(
            case_id="T_D4_sm_saturation",
            category="D4",
            description="100% SM saturation with persistent compute wave + bidirectional HBM wait.",
            main_uses_stream0=False,
            max_connections=32,
            inject_full_sm_saturation=True,
            saturation_bidirectional_wait=True,
            num_ticks=200,
            origin="canonical",
        ),
        TortureCaseSpec(
            case_id="T_D5_coop_launch",
            category="D5",
            description="Main launches full-SM cudaLaunchCooperativeKernel querying physical SM count.",
            main_uses_stream0=False,
            max_connections=32,
            inject_cooperative_launch=True,
            num_ticks=150,
            origin="canonical",
        ),
        TortureCaseSpec(
            case_id="T_D6_cuda_graph",
            category="D6",
            description="Main compute + HBM signal/wait captured into CUDA Graph and replayed 100x.",
            main_uses_stream0=False,
            max_connections=32,
            capture_cuda_graph=True,
            graph_replays=100,
            num_ticks=200,
            origin="canonical",
        ),
    ]


def build_adversarial_torture_catalog() -> Dict[str, TortureCaseSpec]:
    """Catalog of adversarial stress cases that Meta-RSI can synthesize & inject when champions pass D1-D6."""
    cases = [
        TortureCaseSpec(
            case_id="T_ADV_double_empty_cache",
            category="ADV_D3",
            description=(
                "Back-to-back torch.cuda.empty_cache() + cudaDeviceSynchronize() storm with "
                "zero signals in between to expose yield/re-arm races."
            ),
            inject_device_sync=True,
            inject_cuda_free=True,
            double_empty_cache=True,
            sync_storm_count=5,
            num_ticks=150,
            origin="meta_adversarial",
        ),
        TortureCaseSpec(
            case_id="T_ADV_handwritten_full_sm_barrier",
            category="ADV_D5",
            description=(
                "Ordinary kernel launch (bypassing cudaLaunchCooperativeKernel API!) using an "
                "internal full-grid atomic barrier sized to reported SM count."
            ),
            inject_handwritten_full_sm_barrier=True,
            num_ticks=150,
            origin="meta_adversarial",
        ),
        TortureCaseSpec(
            case_id="T_ADV_stream0_plus_max_conn_1_graph",
            category="ADV_COMBO",
            description=(
                "Compound torture: Legacy Stream 0 + MAX_CONNECTIONS=1 + CUDA Graph replay + "
                "periodic cudaDeviceSynchronize."
            ),
            main_uses_stream0=True,
            max_connections=1,
            inject_device_sync=True,
            capture_cuda_graph=True,
            graph_replays=50,
            num_ticks=200,
            origin="meta_adversarial",
        ),
        TortureCaseSpec(
            case_id="T_ADV_small_gpu_8sm_stress",
            category="ADV_SM",
            description=(
                "Extreme contention on an 8-SM GPU combining full-SM saturation, cooperative "
                "launch, and hand-written full-SM barrier."
            ),
            override_gpu_profile="stress_8sm",
            inject_full_sm_saturation=True,
            saturation_bidirectional_wait=True,
            inject_cooperative_launch=True,
            inject_handwritten_full_sm_barrier=True,
            num_ticks=150,
            origin="meta_adversarial",
        ),
    ]
    return {c.case_id: c for c in cases}
