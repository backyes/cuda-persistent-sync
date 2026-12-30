"""Canonical D1-D6 torture suite, RQGM parametric Red-Team generator, and Blind Held-Out OOD suite."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Dict, List, Optional, Tuple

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
    """Seed adversarial catalog used alongside dynamic RQGM Red-Team synthesis."""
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


def build_blind_ood_suite() -> List[TortureCaseSpec]:
    """Held-out Blind OOD regression suite (NEVER used in inner-loop search!).

    Guards against RSIBench-Data non-monotonic over-peak degradation (Ch. 12.1) and
    KernelEvolve OOD generalization failure (Ch. 0.3 Lesson 4) prior to CAS promotion.
    """
    return [
        TortureCaseSpec(
            case_id="T_OOD_unseen_4090_compound",
            category="OOD_ARCH",
            description="Unseen Ada RTX 4090 profile: Stream 0 + MAX_CONN=1 + double empty_cache + Graph + hand-written barrier.",
            override_gpu_profile="ada_4090",
            main_uses_stream0=True,
            max_connections=1,
            inject_device_sync=True,
            inject_cuda_free=True,
            double_empty_cache=True,
            sync_storm_count=6,
            inject_handwritten_full_sm_barrier=True,
            capture_cuda_graph=True,
            graph_replays=120,
            num_ticks=250,
            origin="blind_ood",
        ),
        TortureCaseSpec(
            case_id="T_OOD_multistream_saturation_storm",
            category="OOD_MULTI",
            description="4 concurrent main streams + 100% SM saturation bidirectional wait + cooperative launch + sync storm.",
            multi_main_streams=4,
            main_uses_stream0=True,
            max_connections=1,
            inject_device_sync=True,
            sync_storm_count=8,
            inject_full_sm_saturation=True,
            saturation_bidirectional_wait=True,
            inject_cooperative_launch=True,
            num_ticks=250,
            origin="blind_ood",
        ),
        TortureCaseSpec(
            case_id="T_OOD_8sm_full_gauntlet",
            category="OOD_STRESS",
            description="Extreme 8-SM GPU running every deadlock stressor simultaneously.",
            override_gpu_profile="stress_8sm",
            main_uses_stream0=True,
            max_connections=1,
            inject_device_sync=True,
            inject_cuda_free=True,
            double_empty_cache=True,
            sync_storm_count=4,
            inject_full_sm_saturation=True,
            saturation_bidirectional_wait=True,
            inject_cooperative_launch=True,
            inject_handwritten_full_sm_barrier=True,
            capture_cuda_graph=True,
            graph_replays=80,
            multi_main_streams=2,
            num_ticks=200,
            origin="blind_ood",
        ),
    ]


class RedTeamAdversarialGenerator:
    """RQGM-inspired Red-Team population that synthesizes parameterized compound stress tests.

    Instead of exhausting a static 4-case list, Red Team generates new compound
    TortureCaseSpec candidates targeting active Blue Pareto champions and picks the
    candidate with highest champion-exposure fitness (subject to pure-main baseline validity).
    """

    def __init__(self, seed: int = 999) -> None:
        self.rng = random.Random(seed)
        self.static_seeds = build_adversarial_torture_catalog()
        self.red_generation: int = 0

    def synthesize_candidate_pool(
        self, blue_champions: List[Any], active_ids: set[str]
    ) -> List[TortureCaseSpec]:
        """Generate targeted static + parametrically mutated Red-Team torture candidates."""
        pool: List[TortureCaseSpec] = []

        # 1. Targeted priority attacks from static catalog if not yet active
        if (
            "T_ADV_handwritten_full_sm_barrier" not in active_ids
            and any(r.genome.sm_partition_mode != "green_ctx_complementary" for r in blue_champions)
        ):
            pool.append(self.static_seeds["T_ADV_handwritten_full_sm_barrier"])
        for cid, spec in self.static_seeds.items():
            if cid not in active_ids and spec not in pool:
                pool.append(spec)

        # 2. Parametric RQGM compound stress mutations (Red-Team evolutionary offspring)
        self.red_generation += 1
        profiles = [None, "stress_8sm", "ada_4090"]
        for i in range(6):
            use_s0 = self.rng.choice([False, True])
            max_conn = self.rng.choice([1, 8, 32])
            sync_storm = self.rng.choice([0, 3, 6])
            dbl_cache = self.rng.choice([False, True]) if sync_storm > 0 else False
            sat = self.rng.choice([False, True])
            coop = self.rng.choice([False, True])
            hand_barrier = self.rng.choice([False, True])
            graph = self.rng.choice([False, True])
            multi_s = self.rng.choice([1, 2, 4])
            prof = self.rng.choice(profiles)

            # Guarantee non-trivial compound stressor (>= 2 stressors active)
            active_stressors = sum(
                [use_s0, max_conn == 1, sync_storm > 0, sat, coop, hand_barrier, graph, multi_s > 1]
            )
            if active_stressors < 2:
                hand_barrier = True
                max_conn = 1

            sig = hashlib.sha256(
                json.dumps(
                    [use_s0, max_conn, sync_storm, dbl_cache, sat, coop, hand_barrier, graph, multi_s, prof],
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:8]
            cid = f"T_RED_g{self.red_generation}_{sig}"
            if cid in active_ids:
                continue

            pool.append(
                TortureCaseSpec(
                    case_id=cid,
                    category="RQGM_RED",
                    description=(
                        f"RQGM Red-Team evolved stressor (s0={use_s0}, conn={max_conn}, "
                        f"sync={sync_storm}, sat={sat}, coop={coop}, hw_bar={hand_barrier}, "
                        f"graph={graph}, streams={multi_s}, prof={prof or 'target'})."
                    ),
                    main_uses_stream0=use_s0,
                    max_connections=max_conn,
                    inject_device_sync=sync_storm > 0,
                    inject_cuda_free=dbl_cache,
                    double_empty_cache=dbl_cache,
                    sync_storm_count=sync_storm,
                    inject_full_sm_saturation=sat,
                    saturation_bidirectional_wait=sat,
                    inject_cooperative_launch=coop,
                    inject_handwritten_full_sm_barrier=hand_barrier,
                    capture_cuda_graph=graph,
                    graph_replays=60 if graph else 0,
                    multi_main_streams=multi_s,
                    override_gpu_profile=prof,
                    num_ticks=180,
                    origin="meta_adversarial",
                )
            )
        return pool

    def select_sharpest_attack(
        self,
        backend: Any,
        blue_champions: List[Any],
        active_ids: set[str],
    ) -> Tuple[Optional[TortureCaseSpec], int]:
        """Score Red-Team pool by number of Blue champions exposed; return sharpest valid attack."""
        if not blue_champions:
            return None, 0
        candidates = self.synthesize_candidate_pool(blue_champions, active_ids)
        if not candidates:
            return None, 0

        best_spec: Optional[TortureCaseSpec] = None
        best_exposed = -1
        for spec in candidates:
            # Guardrail: must pass pure main-model baseline
            if not backend.run_pure_main_baseline(spec).passed:
                continue
            exposed = sum(
                1
                for champ in blue_champions
                if not backend.run_torture_case(champ.genome, spec).passed
            )
            # Prefer highest exposure; break ties in favor of canonical static adversarial seeds first
            is_static = spec.case_id in self.static_seeds
            score = (exposed, 1 if is_static else 0)
            best_score = (
                best_exposed,
                1 if (best_spec and best_spec.case_id in self.static_seeds) else 0,
            )
            if best_spec is None or score > best_score:
                best_spec = spec
                best_exposed = exposed

        return best_spec, max(0, best_exposed)
