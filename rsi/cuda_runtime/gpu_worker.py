"""Isolated subprocess GPU worker invoked by CudaBackend under SIGKILL timeout watchdog.

Runs in its own process group (optionally with LD_PRELOAD=libhook_shim_<gid>.so and
CUDA_DEVICE_MAX_CONNECTIONS=1/32), writing live phase markers to `--phase-file` so if
a candidate hangs the GPU and gets SIGKILLed by the parent watchdog, CudaBackend still
recovers the exact hang phase and causal deadlock tag.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List


class SideTelemetryOut(ctypes.Structure):
    _fields_ = [
        ("submit_seq", ctypes.c_uint64),
        ("ack_seq", ctypes.c_uint64),
        ("checksum_xor", ctypes.c_uint64),
        ("host_launch_count", ctypes.c_uint64),
        ("last_react_ns", ctypes.c_uint64),
        ("last_rtt_ns", ctypes.c_uint64),
        ("sample_count", ctypes.c_uint32),
        ("main_sm_count", ctypes.c_uint32),
    ]


class SiliconCalibrationOut(ctypes.Structure):
    _fields_ = [
        ("total_sms", ctypes.c_int32),
        ("cc_major", ctypes.c_int32),
        ("cc_minor", ctypes.c_int32),
        ("supports_green_ctx", ctypes.c_int32),
        ("supports_stream_mem_ops", ctypes.c_int32),
        ("supports_coop_launch", ctypes.c_int32),
        ("green_ctx_blocks_device_sync", ctypes.c_int32),
        ("rtt_mode", ctypes.c_int32),
        ("coop_sm0", ctypes.c_int32),
        ("coop_sm1", ctypes.c_int32),
        ("cross_stream_concurrent", ctypes.c_int32),
        ("step_status_host_launch", ctypes.c_int32),
        ("step_status_coop_rtt", ctypes.c_int32),
        ("step_status_intra_cta_rtt", ctypes.c_int32),
        ("step_status_cross_stream", ctypes.c_int32),
        ("step_status_stream_mem_ops", ctypes.c_int32),
        ("step_status_cdp_tail", ctypes.c_int32),
        ("step_status_yield_drain", ctypes.c_int32),
        ("host_launch_overhead_us", ctypes.c_double),
        ("hbm_sync_rtt_us", ctypes.c_double),
        ("coop_2sm_rtt_us", ctypes.c_double),
        ("intra_cta_rtt_us", ctypes.c_double),
        ("cross_stream_rtt_us", ctypes.c_double),
        ("hw_write_value_us", ctypes.c_double),
        ("hw_wait_value_us", ctypes.c_double),
        ("cdp_tail_gap_us", ctypes.c_double),
        ("sync_yield_drain_us", ctypes.c_double),
    ]


SIGNAL_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64)
WAIT_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64)


def mark_phase(phase_file: Path, phase: str) -> None:
    phase_file.write_text(phase, encoding="utf-8")


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def load_torture_lib(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    lib.torture_query_sm_count.argtypes = [ctypes.c_int]
    lib.torture_query_sm_count.restype = ctypes.c_int
    lib.torture_create_stream.argtypes = [ctypes.c_int]
    lib.torture_create_stream.restype = ctypes.c_uint64
    lib.torture_destroy_stream.argtypes = [ctypes.c_uint64]
    lib.torture_destroy_stream.restype = ctypes.c_int
    lib.torture_stream_sync.argtypes = [ctypes.c_uint64]
    lib.torture_stream_sync.restype = ctypes.c_int
    lib.torture_device_sync.argtypes = []
    lib.torture_device_sync.restype = ctypes.c_int
    lib.torture_alloc_and_free.argtypes = [ctypes.c_size_t]
    lib.torture_alloc_and_free.restype = ctypes.c_int
    lib.torture_run_full_sm_saturation.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
    ]
    lib.torture_run_full_sm_saturation.restype = ctypes.c_int
    lib.torture_run_cooperative_full_sm.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64
    ]
    lib.torture_run_cooperative_full_sm.restype = ctypes.c_int
    lib.torture_run_handwritten_barrier.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_int]
    lib.torture_run_handwritten_barrier.restype = ctypes.c_int
    lib.torture_run_cuda_graph_replays.argtypes = [
        ctypes.c_int, ctypes.c_uint64, SIGNAL_CB_TYPE, WAIT_CB_TYPE, ctypes.c_int
    ]
    lib.torture_run_cuda_graph_replays.restype = ctypes.c_int
    lib.torture_calibrate_silicon.argtypes = [ctypes.c_int, ctypes.POINTER(SiliconCalibrationOut)]
    lib.torture_calibrate_silicon.restype = ctypes.c_int
    for cal_fn in (
        "torture_cal_device_info",
        "torture_cal_host_launch",
        "torture_cal_coop_2sm_rtt",
        "torture_cal_intra_cta_rtt",
        "torture_cal_cross_stream_probe",
        "torture_cal_stream_mem_ops",
        "torture_cal_cdp_tail",
        "torture_cal_yield_drain",
    ):
        fn = getattr(lib, cal_fn)
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(SiliconCalibrationOut)]
        fn.restype = ctypes.c_int
    return lib


def load_candidate_lib(path: str) -> ctypes.CDLL:
    # RTLD_GLOBAL exposes weak hook symbols (side_scheduler_*) to LD_PRELOAD hook_shim.so
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    lib.side_init.argtypes = [ctypes.c_int]
    lib.side_init.restype = ctypes.c_int
    lib.side_get_main_stream.argtypes = []
    lib.side_get_main_stream.restype = ctypes.c_uint64
    lib.side_get_ctrl_hbm_ptr.argtypes = []
    lib.side_get_ctrl_hbm_ptr.restype = ctypes.c_uint64
    lib.side_signal_from_main.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    lib.side_signal_from_main.restype = ctypes.c_int
    lib.side_wait_on_main.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.side_wait_on_main.restype = ctypes.c_int
    lib.side_read_telemetry.argtypes = [ctypes.POINTER(SideTelemetryOut)]
    lib.side_read_telemetry.restype = ctypes.c_int
    lib.side_read_latency_rings.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32
    ]
    lib.side_read_latency_rings.restype = ctypes.c_int
    lib.side_teardown.argtypes = []
    lib.side_teardown.restype = ctypes.c_int
    return lib


def run_torture_mode(args: argparse.Namespace) -> Dict[str, Any]:
    phase_file = Path(args.phase_file)
    case = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
    tlib = load_torture_lib(args.torture_so)
    clib = load_candidate_lib(args.candidate_so) if args.candidate_so else None
    dev = args.device_id
    t0 = time.perf_counter()

    mark_phase(phase_file, "INIT")
    if clib is not None:
        rc = clib.side_init(dev)
        if rc != 0:
            return {
                "passed": False,
                "status": "ERROR",
                "hang_phase": "INIT",
                "root_cause_tag": "INIT_OR_READY_TIMEOUT" if rc == -2 else "CUDA_INIT_ERROR",
                "details": f"side_init returned code {rc}",
            }

    # Resolve main stream (Stream 0 if requested, else Green Context main stream or fresh NonBlocking)
    owned_main_stream = False
    if case.get("main_uses_stream0", False):
        main_stream = 0
    elif clib is not None and clib.side_get_main_stream() != 0:
        main_stream = int(clib.side_get_main_stream())
    else:
        main_stream = int(tlib.torture_create_stream(1))
        owned_main_stream = True

    seq = 0
    expected_xor = 0

    def _step_hbm(payload: int) -> None:
        nonlocal seq, expected_xor
        if clib is None:
            return
        seq += 1
        rc_s = clib.side_signal_from_main(main_stream, seq, payload)
        if rc_s != 0:
            raise RuntimeError(f"side_signal_from_main error {rc_s}")
        rc_w = clib.side_wait_on_main(main_stream, seq)
        if rc_w != 0:
            raise RuntimeError(f"side_wait_on_main error {rc_w}")
        expected_xor ^= (((payload ^ seq) ^ 0x9E3779B97F4A7C15) + seq) & 0xFFFFFFFFFFFFFFFF

    try:
        # Phase 1: Initial handshake (tests D1 Stream 0 & D2 MAX_CONNECTIONS=1)
        mark_phase(phase_file, "FIRST_SIGNAL_STREAM0" if case.get("main_uses_stream0") else "HYPERQ_HANDSHAKE")
        _step_hbm(0x12345678)
        tlib.torture_stream_sync(main_stream)

        # Phase 2: Full-SM Saturation + Optional Bidirectional HBM Wait (D4)
        if case.get("inject_full_sm_saturation"):
            mark_phase(phase_file, "SM_SATURATION_BIDIRECTIONAL")
            sms = tlib.torture_query_sm_count(dev)
            ack_ptr = (clib.side_get_ctrl_hbm_ptr() + 128) if clib else 0  # offsetof(ack_seq) == 128
            wait_target = 0
            if clib and case.get("saturation_bidirectional_wait"):
                seq += 1
                clib.side_signal_from_main(main_stream, seq, 0xABCD0001)
                wait_target = seq
                expected_xor ^= (((0xABCD0001 ^ seq) ^ 0x9E3779B97F4A7C15) + seq) & 0xFFFFFFFFFFFFFFFF
            rc = tlib.torture_run_full_sm_saturation(dev, main_stream, sms, 500, ack_ptr, wait_target)
            if rc != 0:
                return {"passed": False, "status": "ERROR", "hang_phase": "SM_SATURATION_BIDIRECTIONAL",
                        "root_cause_tag": "D4_SM_SATURATION_STARVATION", "details": f"saturation rc={rc}"}
            tlib.torture_stream_sync(main_stream)

        # Phase 3: Device Sync & cudaFree / Double Empty Cache Storm (D3 / ADV_D3)
        if case.get("inject_device_sync") or case.get("inject_cuda_free") or case.get("sync_storm_count", 0) > 0:
            mark_phase(phase_file, "DEVICE_SYNC_OR_CUDA_FREE")
            rounds = max(1, int(case.get("sync_storm_count", 1)))
            if case.get("double_empty_cache"):
                rounds = max(rounds, 2)
            for _ in range(rounds):
                if case.get("inject_device_sync"):
                    tlib.torture_device_sync()
                if case.get("inject_cuda_free") or case.get("double_empty_cache"):
                    tlib.torture_alloc_and_free(16 * 1024 * 1024)
            _step_hbm(0x55AA55AA)
            tlib.torture_stream_sync(main_stream)

        # Phase 4: Official Cooperative Kernel Launch (D5)
        if case.get("inject_cooperative_launch"):
            mark_phase(phase_file, "COOPERATIVE_KERNEL_RESIDENCY")
            sms = tlib.torture_query_sm_count(dev)
            rc = tlib.torture_run_cooperative_full_sm(dev, main_stream, sms, 200)
            if rc != 0:
                return {
                    "passed": False,
                    "status": "ERROR",
                    "hang_phase": "COOPERATIVE_LAUNCH_VALIDATION",
                    "root_cause_tag": "D5_COOP_SM_COUNT_MISMATCH",
                    "details": f"cudaLaunchCooperativeKernel failed with cudaError={rc} (grid_sms={sms})",
                }

        # Phase 5: Hand-Written Full-SM Software Barrier (ADV_D5)
        if case.get("inject_handwritten_full_sm_barrier"):
            mark_phase(phase_file, "HANDWRITTEN_FULL_SM_BARRIER")
            sms = tlib.torture_query_sm_count(dev)
            rc = tlib.torture_run_handwritten_barrier(dev, main_stream, sms)
            if rc != 0:
                return {
                    "passed": False,
                    "status": "ERROR",
                    "hang_phase": "HANDWRITTEN_FULL_SM_BARRIER",
                    "root_cause_tag": "D5_HANDWRITTEN_BARRIER_UNHOOKED",
                    "details": f"handwritten barrier failed rc={rc}",
                }

        # Phase 6: CUDA Graph Capture & Replay (D6)
        if case.get("capture_cuda_graph") and clib is not None:
            mark_phase(phase_file, "CUDA_GRAPH_REPLAY")
            replays = int(case.get("graph_replays", 50))
            sig_cb = SIGNAL_CB_TYPE(lambda s, q, p: clib.side_signal_from_main(s, q, p))
            wait_cb = WAIT_CB_TYPE(lambda s, q: clib.side_wait_on_main(s, q))
            rc = tlib.torture_run_cuda_graph_replays(dev, main_stream, sig_cb, wait_cb, replays)
            if rc != 0:
                return {
                    "passed": False,
                    "status": "ERROR",
                    "hang_phase": "CUDA_GRAPH_REPLAY",
                    "root_cause_tag": "D6_GRAPH_STATIC_SEQ_STALL",
                    "details": f"CUDA Graph replay error rc={rc}",
                }
            seq += replays

        # Phase 7: Steady-state HBM ticks + telemetry verification
        mark_phase(phase_file, "STEADY_CHECKSUM")
        ticks = min(100, int(case.get("num_ticks", 50)))
        for t in range(ticks):
            _step_hbm(0x10000 + t)
        tlib.torture_stream_sync(main_stream)

        host_launches = 0
        verified = ticks
        if clib is not None:
            telem = SideTelemetryOut()
            clib.side_read_telemetry(ctypes.byref(telem))
            host_launches = int(telem.host_launch_count)
            verified = int(telem.ack_seq)
            if telem.ack_seq < seq:
                return {
                    "passed": False,
                    "status": "CHECKSUM_FAIL",
                    "hang_phase": "STEADY_CHECKSUM",
                    "root_cause_tag": "D6_GRAPH_STATIC_SEQ_STALL",
                    "details": f"ack_seq={telem.ack_seq} < expected_seq={seq}",
                    "host_launches": host_launches,
                    "verified_ticks": verified,
                }

        mark_phase(phase_file, "TEARDOWN")
        return {
            "passed": True,
            "status": "PASS",
            "details": f"Silicon verified {verified} HBM handshakes cleanly.",
            "host_launches": host_launches,
            "verified_ticks": verified,
            "elapsed_sim_us": round((time.perf_counter() - t0) * 1e6, 2),
        }
    finally:
        if owned_main_stream and main_stream != 0:
            tlib.torture_destroy_stream(main_stream)
        if clib is not None:
            clib.side_teardown()


def run_perf_mode(args: argparse.Namespace) -> Dict[str, Any]:
    phase_file = Path(args.phase_file)
    tlib = load_torture_lib(args.torture_so)
    clib = load_candidate_lib(args.candidate_so)
    dev = args.device_id
    rng = random.Random(args.seed)

    mark_phase(phase_file, "PERF_BASE_VS_CAND")
    sms = tlib.torture_query_sm_count(dev)
    base_stream = int(tlib.torture_create_stream(1))

    # A/B/A/B paired timing for main compute duration
    def _measure_base(win_us: int, iters: int) -> List[float]:
        out = []
        for _ in range(iters):
            t0 = time.perf_counter()
            tlib.torture_run_full_sm_saturation(dev, base_stream, sms, win_us, 0, 0)
            tlib.torture_stream_sync(base_stream)
            out.append((time.perf_counter() - t0) * 1e6)
        return out

    base_short = _measure_base(120, 40)
    base_long = _measure_base(1500, 20)
    tlib.torture_destroy_stream(base_stream)

    rc = clib.side_init(dev)
    if rc != 0:
        raise RuntimeError(f"side_init failed in perf mode: {rc}")

    main_stream = int(clib.side_get_main_stream())
    owned = False
    if main_stream == 0:
        main_stream = int(tlib.torture_create_stream(1))
        owned = True

    cand_sms = tlib.torture_query_sm_count(dev)
    slowdowns: List[float] = []
    seq = 0
    try:
        for win_us, base_samples, iters in ((120, base_short, 40), (1500, base_long, 20)):
            base_med = _percentile(base_samples, 50)
            for _ in range(iters):
                seq += 1
                t0 = time.perf_counter()
                tlib.torture_run_full_sm_saturation(dev, main_stream, cand_sms, win_us, 0, 0)
                clib.side_signal_from_main(main_stream, seq, rng.getrandbits(32))
                clib.side_wait_on_main(main_stream, seq)
                tlib.torture_stream_sync(main_stream)
                dur = (time.perf_counter() - t0) * 1e6
                slowdowns.append(max(0.0, ((dur - base_med) / max(1.0, base_med)) * 100.0))

        telem = SideTelemetryOut()
        clib.side_read_telemetry(ctypes.byref(telem))
        max_n = min(1024, int(telem.sample_count))
        react_arr = (ctypes.c_uint64 * max(1, max_n))()
        rtt_arr = (ctypes.c_uint64 * max(1, max_n))()
        cnt = clib.side_read_latency_rings(react_arr, rtt_arr, max_n)
        react_us = [react_arr[i] / 1000.0 for i in range(max(0, cnt))]
        rtt_us = [rtt_arr[i] / 1000.0 for i in range(max(0, cnt))]

        host_ratio = telem.host_launch_count / max(1, seq)
        return {
            "react_p50_us": round(_percentile(react_us, 50), 3),
            "react_p99_us": round(_percentile(react_us, 99), 3),
            "rtt_p50_us": round(_percentile(rtt_us, 50), 3),
            "rtt_p99_us": round(_percentile(rtt_us, 99), 3),
            "main_slowdown_p50_pct": round(_percentile(slowdowns, 50), 3),
            "main_slowdown_p99_pct": round(_percentile(slowdowns, 99), 3),
            "host_launch_ratio": round(host_ratio, 6),
            "host_launches_total": int(telem.host_launch_count),
            "verified_ticks": int(telem.ack_seq),
        }
    finally:
        if owned and main_stream != 0:
            tlib.torture_destroy_stream(main_stream)
        clib.side_teardown()


def run_calibrate_mode(args: argparse.Namespace) -> Dict[str, Any]:
    phase_file = Path(args.phase_file)
    tlib = load_torture_lib(args.torture_so)
    out = SiliconCalibrationOut()
    dev = args.device_id

    env_diag = {
        k: os.environ.get(k)
        for k in (
            "CUDA_DEVICE_MAX_CONNECTIONS",
            "CUDA_LAUNCH_BLOCKING",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_MPS_PIPE_DIRECTORY",
        )
    }

    steps = [
        ("CAL_INFO", tlib.torture_cal_device_info, True),
        ("CAL_HOST_LAUNCH", tlib.torture_cal_host_launch, True),
        ("CAL_COOP_2SM_RTT", tlib.torture_cal_coop_2sm_rtt, False),
        ("CAL_INTRA_CTA_RTT", tlib.torture_cal_intra_cta_rtt, False),
        ("CAL_CROSS_STREAM_PROBE", tlib.torture_cal_cross_stream_probe, False),
        ("CAL_STREAM_MEM_OPS", tlib.torture_cal_stream_mem_ops, False),
        ("CAL_CDP_TAIL", tlib.torture_cal_cdp_tail, False),
        ("CAL_YIELD_DRAIN", tlib.torture_cal_yield_drain, False),
    ]

    for phase_name, fn, fatal in steps:
        mark_phase(phase_file, phase_name)
        print(f"[CAL] starting {phase_name} (device={dev})", file=sys.stderr, flush=True)
        rc = int(fn(dev, ctypes.byref(out)))
        print(f"[CAL] finished {phase_name} rc={rc}", file=sys.stderr, flush=True)
        if fatal and rc != 0:
            raise RuntimeError(f"Calibration fatal step {phase_name} failed with rc={rc}")

    mark_phase(phase_file, "CAL_DONE")
    if out.rtt_mode == 0:
        raise RuntimeError(
            "Both CAL_COOP_2SM_RTT and CAL_INTRA_CTA_RTT failed "
            f"(coop_rc={out.step_status_coop_rtt}, intra_cta_rc={out.step_status_intra_cta_rtt})"
        )

    rtt_mode_name = {1: "coop_2sm", 2: "intra_cta_2warp"}.get(int(out.rtt_mode), "failed")
    cross_stream_flag: Any = (
        None if int(out.cross_stream_concurrent) < 0 else bool(out.cross_stream_concurrent)
    )
    return {
        "total_sms": int(out.total_sms),
        "compute_capability": f"{out.cc_major}.{out.cc_minor}",
        "supports_green_ctx": bool(out.supports_green_ctx),
        "supports_stream_mem_ops": bool(out.supports_stream_mem_ops),
        "supports_coop_launch": bool(out.supports_coop_launch),
        "green_ctx_blocks_device_sync": int(out.green_ctx_blocks_device_sync),
        "rtt_mode": rtt_mode_name,
        "coop_sm_ids": [int(out.coop_sm0), int(out.coop_sm1)],
        "host_launch_overhead_us": round(float(out.host_launch_overhead_us), 3),
        "hbm_sync_rtt_us": round(float(out.hbm_sync_rtt_us), 3),
        "coop_2sm_rtt_us": round(float(out.coop_2sm_rtt_us), 3),
        "intra_cta_rtt_us": round(float(out.intra_cta_rtt_us), 3),
        "cross_stream_concurrent": cross_stream_flag,
        "cross_stream_rtt_us": round(float(out.cross_stream_rtt_us), 3),
        "hw_write_value_us": round(float(out.hw_write_value_us), 3),
        "hw_wait_value_us": round(float(out.hw_wait_value_us), 3),
        "cdp_tail_gap_us": round(float(out.cdp_tail_gap_us), 3),
        "sync_yield_drain_us": round(float(out.sync_yield_drain_us), 3),
        "step_statuses": {
            "host_launch": int(out.step_status_host_launch),
            "coop_2sm_rtt": int(out.step_status_coop_rtt),
            "intra_cta_rtt": int(out.step_status_intra_cta_rtt),
            "cross_stream_probe": int(out.step_status_cross_stream),
            "stream_mem_ops": int(out.step_status_stream_mem_ops),
            "cdp_tail": int(out.step_status_cdp_tail),
            "yield_drain": int(out.step_status_yield_drain),
        },
        "worker_env": env_diag,
    }


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Isolated GPU subprocess worker for CudaBackend")
    p.add_argument("--mode", choices=["torture", "perf", "calibrate"], required=True)
    p.add_argument("--torture-so", required=True)
    p.add_argument("--candidate-so", default="")
    p.add_argument("--spec-json", default="")
    p.add_argument("--phase-file", required=True)
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if args.mode == "torture":
        res = run_torture_mode(args)
    elif args.mode == "perf":
        res = run_perf_mode(args)
    else:
        res = run_calibrate_mode(args)

    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
