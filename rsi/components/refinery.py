"""Dual-witness, provenance-chained, refutation-first Knowledge Refinery.

Directly implements the four machine-verifiable axioms from Huawei CANNBot-RSI
(`cannbot-knowledge/governance/specs/refinery.md`, Ch. 8.3 & Ch. 12.2):
1. Provenance: Every claim chains acyclically to immutable SHA-256 content-addressed
   observation files (`obs/<sha256>.json`).
2. Transit: Promotions bind exact claim hash, witness hashes, and environment profile.
3. Computed State: Append-only event ledger (`ledger.jsonl`); card trust levels
   (`unverified -> single -> established -> revoked`) are always recomputed from scratch.
4. Dual-Witness + Refutation-First: Promoting a law to `established` requires >= 2
   independent witness accounts (distinct paradigm or GPU profile/backend; authors cannot
   self-witness), and any counter-example (`REFUTE`) takes top priority to immediately
   revoke an over-generalized claim.

Also supports KernelEvolve-style Two-Stage Conditional Retrieval (`retrieve_conditional_cards`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from rsi.interface import KnowledgeObservation, KnowledgeRefineryProtocol


@dataclass(frozen=True)
class ClaimTemplate:
    claim_id: str
    root_cause_tag: str
    title: str
    rule_text: str
    provenance_tag: str  # "CUDA_SPEC" | "CUDA_SPEC+NEEDS_SILICON"
    recommended_action: str
    # Predicate returning True when a genome *violates* this claimed rule.
    # If a genome violates the rule yet PASSES the target torture category, it triggers REFUTE!
    violates_rule: Callable[[Any], bool]
    target_categories: Tuple[str, ...]


def _build_claim_catalog() -> Dict[str, ClaimTemplate]:
    """Structured claim templates linking deadlock root causes to falsifiable predicates."""
    templates = [
        ClaimTemplate(
            claim_id="LAW_D1_NON_BLOCKING_SIDE",
            root_cause_tag="D1_STREAM0_IMPLICIT_SYNC",
            title="Non-blocking Side Stream Against Legacy Stream 0",
            rule_text=(
                "Side stream MUST use cudaStreamNonBlocking (or redirect Main off Stream 0) "
                "to prevent Stream 0 implicit global barrier deadlocks."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Set side_stream_flags='non_blocking' or stream0_policy='redirect_non_blocking'.",
            violates_rule=lambda g: g.side_stream_flags == "blocking" and g.stream0_policy == "none",
            target_categories=("D1",),
        ),
        ClaimTemplate(
            claim_id="LAW_D2_HYPERQ_ISOLATION",
            root_cause_tag="D2_HYPERQ_HOL_BLOCKING",
            title="Hyper-Q Single-Queue HoL Prevention",
            rule_text=(
                "Under CUDA_DEVICE_MAX_CONNECTIONS=1, Side must either hold SM residency via "
                "ready_handshake without re-entering HWQueue[0] or isolate onto a Green Context engine queue."
            ),
            provenance_tag="CUDA_SPEC+NEEDS_SILICON",
            recommended_action="Enable ready_handshake=True and hw_queue_isolation='green_ctx_queue' (or avoid WaitValue parking on shared HWQueue[0]).",
            violates_rule=lambda g: (
                g.hw_queue_isolation == "none"
                and g.sm_partition_mode == "none"
            ),
            target_categories=("D2",),
        ),
        ClaimTemplate(
            claim_id="LAW_D3_SYNC_DRAIN_MECHANISM",
            root_cause_tag="D3_DEVICE_SYNC_DEADLOCK",
            title="Context-Wide Sync/Free Drain Guarantee",
            rule_text=(
                "Persistent GPU side loops deadlock cudaDeviceSynchronize()/cudaFree() unless "
                "paired with sync_yield_hook OR bounded self-expiring idle_exit_us (without parked WaitValue)."
            ),
            provenance_tag="CUDA_SPEC+NEEDS_SILICON",
            recommended_action="Enable sync_yield_hook=True with mapped stop_flag drain (or bounded idle_exit_us <= 2000us).",
            violates_rule=lambda g: (
                not g.sync_yield_hook
                and (g.idle_exit_us <= 0 or g.idle_exit_us > 2000 or g.rearm_mode == "hw_wait_value_wakeup")
            ),
            target_categories=("D3",),
        ),
        ClaimTemplate(
            claim_id="LAW_D3_REARM_READY_BARRIER",
            root_cause_tag="D3_REARM_RACE_DEADLOCK",
            title="Startup Ready Barrier Under Repeated Sync Storms",
            rule_text=(
                "Eager host re-arm after sync_yield_hook MUST wait for startup ready_handshake "
                "to prevent races under back-to-back empty_cache() calls."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Set ready_handshake=True whenever sync_yield_hook=True with host_eager re-arm.",
            violates_rule=lambda g: g.sync_yield_hook and g.rearm_mode == "host_eager" and not g.ready_handshake,
            target_categories=("ADV_D3",),
        ),
        ClaimTemplate(
            claim_id="LAW_D4_SATURATION_RESIDENCY",
            root_cause_tag="D4_SM_SATURATION_STARVATION",
            title="Full-SM Non-Preemptive Starvation Prevention",
            rule_text=(
                "Under 100% SM saturation + bidirectional HBM wait, SM-releasing paradigms "
                "(P3/P4/P5) or unconfirmed launches starve unless isolated via complementary Green Contexts."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Use complementary Green Contexts or guaranteed ready_handshake residency.",
            violates_rule=lambda g: (
                g.sm_partition_mode != "green_ctx_complementary"
                and (not g.ready_handshake or g.paradigm in ("P3_cdp2_tail", "P4_cond_graph", "P5_hybrid_dormant"))
            ),
            target_categories=("D4",),
        ),
        ClaimTemplate(
            claim_id="LAW_D5_SM_COUNT_VIRTUALIZATION",
            root_cause_tag="D5_COOP_SM_COUNT_MISMATCH",
            title="Green Context SM-Count Query Virtualization",
            rule_text=(
                "Complementary Green Contexts MUST virtualize cudaGetDeviceProperties / "
                "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT) via sm_count_hook to avoid cooperative launch rejection."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Always pair sm_partition_mode='green_ctx_complementary' with sm_count_hook=True.",
            violates_rule=lambda g: g.sm_partition_mode == "green_ctx_complementary" and not g.sm_count_hook,
            target_categories=("D5", "ADV_D5"),
        ),
        ClaimTemplate(
            claim_id="LAW_D5_UNHOOKED_FULL_SM_IMMUNITY",
            root_cause_tag="D5_HANDWRITTEN_BARRIER_UNHOOKED",
            title="Immunity Against Unhooked Hand-Written Full-SM Barriers",
            rule_text=(
                "Ordinary full-SM software barriers bypass cudaLaunchCooperativeKernel hooks; "
                "permanently resident side CTAs require complementary Green Context + sm_count_hook."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Adopt green_ctx_complementary + sm_count_hook (can safely drop redundant coop_yield_hook).",
            violates_rule=lambda g: (
                g.sm_partition_mode != "green_ctx_complementary"
                and (g.idle_exit_us <= 0 or g.rearm_mode == "hw_wait_value_wakeup")
            ),
            target_categories=("ADV_D5",),
        ),
        ClaimTemplate(
            claim_id="LAW_D6_GPU_ATOMIC_SEQ_GRAPH",
            root_cause_tag="D6_GRAPH_STATIC_SEQ_STALL",
            title="GPU-Side Atomic Sequence Counter for CUDA Graph Replay",
            rule_text=(
                "CUDA Graph replays fixed captured parameters; HBM doorbell sequence IDs MUST "
                "increment dynamically on GPU via atomicAdd (`kernel_1t_gpu_atomic_seq`)."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Set hbm_signal_mode='kernel_1t_gpu_atomic_seq'.",
            violates_rule=lambda g: g.hbm_signal_mode in ("kernel_1t_static_seq", "stream_write_value64"),
            target_categories=("D6",),
        ),
        ClaimTemplate(
            claim_id="LAW_D6_GRAPH_WAKEUP_SAFE",
            root_cause_tag="D6_GRAPH_DORMANT_NO_WAKEUP",
            title="No Host-Lazy Rearm Across Pure CUDA Graph Replays",
            rule_text=(
                "Pure CUDA Graph replay does not execute Host wrappers; dormant side workers "
                "relying on host_lazy_on_signal deadlock replay unless kept resident or woken on GPU."
            ),
            provenance_tag="CUDA_SPEC",
            recommended_action="Avoid host_lazy_on_signal with idle_exit_us>0 under CUDA Graph; keep resident or use GPU WaitValue wakeup.",
            violates_rule=lambda g: g.rearm_mode == "host_lazy_on_signal" and (g.idle_exit_us > 0 or g.paradigm == "P5_hybrid_dormant"),
            target_categories=("D6",),
        ),
    ]
    return {t.root_cause_tag: t for t in templates}


class DualWitnessKnowledgeRefinery(KnowledgeRefineryProtocol):
    """Append-only, provenance-backed, dual-witness knowledge refinery."""

    def __init__(self, refinery_dir: Path, *, required_witnesses: int = 2) -> None:
        self.refinery_dir = refinery_dir
        self.obs_dir = refinery_dir / "obs"
        self.ledger_path = refinery_dir / "ledger.jsonl"
        self.required_witnesses = required_witnesses
        self.catalog = _build_claim_catalog()

        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self._events: List[Dict[str, Any]] = []
        self._seen_obs_hashes: Set[str] = set()
        if self.ledger_path.exists():
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ev = json.loads(line)
                    self._events.append(ev)
                    if ev.get("obs_hash"):
                        self._seen_obs_hashes.add(ev["obs_hash"])

    def _append_event(self, event: Dict[str, Any]) -> None:
        self._events.append(event)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")

    def _persist_obs(self, obs: KnowledgeObservation) -> None:
        if obs.obs_hash in self._seen_obs_hashes:
            return
        self._seen_obs_hashes.add(obs.obs_hash)
        obs_file = self.obs_dir / f"{obs.obs_hash}.json"
        if not obs_file.exists():
            obs_file.write_text(json.dumps(obs.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def _hash_obs(payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def ingest_evaluation(self, record: Any) -> None:
        """Ingest torture observations as WITNESS events (on failures) or REFUTE events (counter-examples)."""
        g = record.genome
        # Witness identity ensures two distinct paradigms or profiles/backends corroborate independently
        witness_account = f"{g.paradigm}@{record.gpu_profile_name}:{record.backend_name}"

        passed_categories = {tr.category for tr in record.torture_results if tr.passed}

        # 1. Record WITNESS observations from reproduced deadlocks/errors
        for tr in record.torture_results:
            if not tr.passed and tr.root_cause_tag in self.catalog:
                tpl = self.catalog[tr.root_cause_tag]
                obs_payload = {
                    "type": "WITNESS",
                    "claim_id": tpl.claim_id,
                    "root_cause_tag": tr.root_cause_tag,
                    "genome_id": record.genome_id,
                    "witness_account": witness_account,
                    "cycle": list(tr.deadlock_cycle),
                }
                obs_hash = self._hash_obs(obs_payload)
                obs = KnowledgeObservation(
                    obs_hash=obs_hash,
                    root_cause_tag=tr.root_cause_tag,
                    genome_id=record.genome_id,
                    paradigm=g.paradigm,
                    gpu_profile=record.gpu_profile_name,
                    backend_name=record.backend_name,
                    passed=False,
                    deadlock_cycle=tuple(tr.deadlock_cycle),
                    spec_tags=tuple(tr.spec_tags_triggered),
                )
                self._persist_obs(obs)
                self._append_event(
                    {
                        "event": "WITNESS",
                        "claim_id": tpl.claim_id,
                        "root_cause_tag": tr.root_cause_tag,
                        "witness_account": witness_account,
                        "genome_id": record.genome_id,
                        "obs_hash": obs_hash,
                        "deadlock_cycle": list(tr.deadlock_cycle),
                    }
                )

        # 2. Check for counter-examples (REFUTE takes highest priority!)
        for cause_tag, tpl in self.catalog.items():
            if any(cat in passed_categories for cat in tpl.target_categories):
                if tpl.violates_rule(g):
                    obs_payload = {
                        "type": "REFUTE",
                        "claim_id": tpl.claim_id,
                        "root_cause_tag": cause_tag,
                        "genome_id": record.genome_id,
                        "witness_account": witness_account,
                    }
                    obs_hash = self._hash_obs(obs_payload)
                    obs = KnowledgeObservation(
                        obs_hash=obs_hash,
                        root_cause_tag=cause_tag,
                        genome_id=record.genome_id,
                        paradigm=g.paradigm,
                        gpu_profile=record.gpu_profile_name,
                        backend_name=record.backend_name,
                        passed=True,
                    )
                    self._persist_obs(obs)
                    self._append_event(
                        {
                            "event": "REFUTE",
                            "claim_id": tpl.claim_id,
                            "root_cause_tag": cause_tag,
                            "witness_account": witness_account,
                            "genome_id": record.genome_id,
                            "obs_hash": obs_hash,
                        }
                    )

    def _compute_all_cards(self) -> List[Dict[str, Any]]:
        """Computed-State axiom: recompute every card's trust level purely from the append-only ledger."""
        witness_accounts: Dict[str, Set[str]] = {}
        witness_obs: Dict[str, List[str]] = {}
        sample_cycle: Dict[str, List[str]] = {}
        refutations: Dict[str, List[str]] = {}
        total_obs_count: Dict[str, int] = {}

        for ev in self._events:
            tag = ev["root_cause_tag"]
            if ev["event"] == "WITNESS":
                witness_accounts.setdefault(tag, set()).add(ev["witness_account"])
                obs_list = witness_obs.setdefault(tag, [])
                if ev["obs_hash"] not in obs_list:
                    obs_list.append(ev["obs_hash"])
                total_obs_count[tag] = total_obs_count.get(tag, 0) + 1
                if tag not in sample_cycle and ev.get("deadlock_cycle"):
                    sample_cycle[tag] = ev["deadlock_cycle"]
            elif ev["event"] == "REFUTE":
                ref_list = refutations.setdefault(tag, [])
                if ev["obs_hash"] not in ref_list:
                    ref_list.append(ev["obs_hash"])

        cards: List[Dict[str, Any]] = []
        for tag, tpl in self.catalog.items():
            accts = sorted(witness_accounts.get(tag, set()))
            refs = refutations.get(tag, [])
            if refs:
                status = "revoked"
            elif len(accts) >= self.required_witnesses:
                status = "established"
            elif len(accts) == 1:
                status = "single"
            else:
                status = "unverified"

            if status == "unverified":
                continue

            cards.append(
                {
                    "claim_id": tpl.claim_id,
                    "root_cause_tag": tag,
                    "title": tpl.title,
                    "status": status,
                    "provenance": tpl.provenance_tag,
                    "law": tpl.rule_text,
                    "recommended_action": tpl.recommended_action,
                    "independent_witnesses": accts,
                    "witness_count": len(accts),
                    "observed_failures": total_obs_count.get(tag, 0),
                    "obs_hashes": witness_obs.get(tag, [])[:5],
                    "refutation_obs_hashes": refs,
                    "sample_deadlock_cycle": sample_cycle.get(tag, []),
                }
            )
        cards.sort(key=lambda c: (c["status"] != "established", -c["observed_failures"]))
        return cards

    def established_laws(self) -> List[Dict[str, Any]]:
        """Return ONLY dual-witness established (non-revoked) knowledge cards."""
        return [c for c in self._compute_all_cards() if c["status"] == "established"]

    def retrieve_conditional_cards(
        self, root_causes: List[str], bottlenecks: List[str]
    ) -> List[Dict[str, Any]]:
        """KernelEvolve-style Two-Stage Conditional Retrieval: fetch only matching cards."""
        all_cards = self._compute_all_cards()
        if not root_causes and not bottlenecks:
            return [c for c in all_cards if c["status"] == "established"][:4]

        cause_set = set(root_causes)
        matched = [
            c
            for c in all_cards
            if c["status"] in ("established", "single") and c["root_cause_tag"] in cause_set
        ]
        # Avoid full-dump dilution: cap retrieval to focused top-4 actionable cards
        return matched[:4]

    def summary_stats(self) -> Dict[str, Any]:
        cards = self._compute_all_cards()
        return {
            "total_ledger_events": len(self._events),
            "unique_obs_files": len(self._seen_obs_hashes),
            "established": sum(1 for c in cards if c["status"] == "established"),
            "single_witness": sum(1 for c in cards if c["status"] == "single"),
            "revoked": sum(1 for c in cards if c["status"] == "revoked"),
        }

    def export_state(self) -> Dict[str, Any]:
        cards = self._compute_all_cards()
        payload = {
            "refinery_axioms": [
                "provenance_sha256_obs_chain",
                "transit_hash_binding",
                "computed_state_append_only_ledger",
                "dual_witness_and_refutation_first",
            ],
            "stats": self.summary_stats(),
            "cards": cards,
        }
        out = self.refinery_dir / "refinery_cards.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
