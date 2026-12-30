"""Content-Addressed Storage (CAS) for atomic Pareto promotion & OOD regression gating.

Combines:
- CANNBot-RSI CAS ReferenceStore atomic promotion (`versioning/`)
- RSIBench-Data non-monotonic over-peak protection (Ch. 12.1): a Pareto winner is
  only atomically promoted to CAS if it also passes the Held-Out Blind OOD Suite!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rsi.interface import CasPromotionRecord, CasStoreProtocol, SuiteFreezeSnapshot


class ContentAddressedPromotionStore(CasStoreProtocol):
    """Stores immutable, hash-addressed CUDA extension bundles with rollback manifest."""

    def __init__(
        self,
        cas_root: Path,
        *,
        bundle_emitter: Callable[[Any, Path], Dict[str, str]],
    ) -> None:
        self.cas_root = cas_root
        self.objects_dir = cas_root / "objects"
        self.manifest_path = cas_root / "cas_manifest.json"
        self.bundle_emitter = bundle_emitter
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self._records: List[CasPromotionRecord] = []

    def promote(
        self,
        genome: Any,
        record: Any,
        suite_snapshot: SuiteFreezeSnapshot,
        ood_report: Dict[str, Any],
    ) -> Optional[CasPromotionRecord]:
        """Atomically promote a verified Pareto candidate into CAS if Blind OOD passes."""
        ood_passed = bool(ood_report.get("passed", False))
        if not record.passed_hard_gates or not ood_passed:
            return None

        gid = record.genome_id
        tmp_dir = self.objects_dir / f"_staging_{gid}"
        bundle = self.bundle_emitter(genome, tmp_dir)

        # Compute deterministic content hash over all emitted files + suite_hash
        h = hashlib.sha256()
        h.update(suite_snapshot.suite_hash.encode("utf-8"))
        for key in sorted(bundle.keys()):
            fpath = Path(bundle[key])
            h.update(key.encode("utf-8"))
            h.update(fpath.read_bytes())
        content_hash = h.hexdigest()[:16]

        final_dir = self.objects_dir / content_hash
        if not final_dir.exists():
            tmp_dir.rename(final_dir)
        else:
            # Content-addressed deduplication: identical bundle already promoted
            for p in tmp_dir.iterdir():
                p.unlink()
            tmp_dir.rmdir()

        final_paths = {
            k: str(final_dir / Path(v).name) for k, v in bundle.items()
        }
        promo = CasPromotionRecord(
            promotion_id=f"cas_{content_hash}",
            content_hash=content_hash,
            genome_id=gid,
            suite_hash=suite_snapshot.suite_hash,
            ood_passed=ood_passed,
            objectives=tuple(record.objectives),
            artifact_paths=final_paths,
        )
        if not any(r.content_hash == content_hash for r in self._records):
            self._records.append(promo)
            self._flush_manifest()
        return promo

    def _flush_manifest(self) -> None:
        payload = {
            "promoted_count": len(self._records),
            "promotions": [r.to_dict() for r in self._records],
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def promoted_records(self) -> List[CasPromotionRecord]:
        return list(self._records)
