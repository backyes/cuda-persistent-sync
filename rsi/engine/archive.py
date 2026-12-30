"""MAP-Elites diversity grid + Exact 3D Pareto Front + Exact 3D Hypervolume archive."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rsi.eval.evaluator import EvaluationRecord, SingleGpuEvaluator


def dominates(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    """Return True if objective vector `a` Pareto-dominates `b` (all maximize)."""
    ge_all = a[0] >= b[0] and a[1] >= b[1] and a[2] >= b[2]
    gt_any = a[0] > b[0] or a[1] > b[1] or a[2] > b[2]
    return ge_all and gt_any


def _area_2d(points_xy: List[Tuple[float, float]]) -> float:
    """Exact 2D dominated area against origin (0, 0) for maximization."""
    if not points_xy:
        return 0.0
    # Sort by x descending, then y descending
    pts = sorted(points_xy, key=lambda p: (p[0], p[1]), reverse=True)
    area = 0.0
    max_y = 0.0
    for x, y in pts:
        if x <= 0.0 or y <= 0.0:
            continue
        if y > max_y:
            area += x * (y - max_y)
            max_y = y
    return area


def compute_hypervolume_3d(points: List[Tuple[float, float, float]]) -> float:
    """Exact 3D Hypervolume against reference point (0, 0, 0) via Z-slice sweep."""
    valid = [(x, y, z) for (x, y, z) in points if x > 0.0 and y > 0.0 and z > 0.0]
    if not valid:
        return 0.0
    z_levels = sorted({z for _, _, z in valid}, reverse=True)
    z_levels.append(0.0)

    hv = 0.0
    for i in range(len(z_levels) - 1):
        z_hi = z_levels[i]
        z_lo = z_levels[i + 1]
        dz = z_hi - z_lo
        if dz <= 0.0:
            continue
        active_xy = [(x, y) for (x, y, z) in valid if z >= z_hi]
        hv += _area_2d(active_xy) * dz
    return round(hv, 6)


class ParetoMapElitesArchive:
    """Maintains all evaluated genomes, 2D MAP-Elites niches, and the valid 3D Pareto frontier."""

    def __init__(self) -> None:
        self.records: Dict[str, EvaluationRecord] = {}
        self.niches: Dict[Tuple[str, str], EvaluationRecord] = {}
        self.niche_visits: Dict[Tuple[str, str], int] = {}
        self.history: List[Dict[str, object]] = []

    def has_genome(self, genome_id: str) -> bool:
        return genome_id in self.records

    def add(self, record: EvaluationRecord) -> Tuple[bool, float]:
        """Insert an evaluated record; returns (improved_archive, delta_hypervolume)."""
        hv_before = self.hypervolume()
        gid = record.genome_id
        self.records[gid] = record

        niche = record.genome.niche_key()
        self.niche_visits[niche] = self.niche_visits.get(niche, 0) + 1

        improved = False
        cur = self.niches.get(niche)
        if cur is None or self._is_better_for_niche(record, cur):
            self.niches[niche] = record
            improved = True

        hv_after = self.hypervolume()
        delta_hv = round(max(0.0, hv_after - hv_before), 6)
        if delta_hv > 0.0:
            improved = True
        return improved, delta_hv

    @staticmethod
    def _is_better_for_niche(cand: EvaluationRecord, cur: EvaluationRecord) -> bool:
        if cand.passed_hard_gates and not cur.passed_hard_gates:
            return True
        if not cand.passed_hard_gates and cur.passed_hard_gates:
            return False
        if cand.passed_hard_gates and cur.passed_hard_gates:
            if dominates(cand.objectives, cur.objectives):
                return True
            if dominates(cur.objectives, cand.objectives):
                return False
            return sum(cand.objectives) > sum(cur.objectives)
        return cand.progress_score > cur.progress_score

    def valid_records(self) -> List[EvaluationRecord]:
        return [r for r in self.records.values() if r.passed_hard_gates]

    def pareto_front(self) -> List[EvaluationRecord]:
        """Return deduplicated non-dominated records passing all hard gates."""
        valid = self.valid_records()
        raw_front: List[EvaluationRecord] = []
        for cand in valid:
            is_dominated = any(
                other.genome_id != cand.genome_id and dominates(other.objectives, cand.objectives)
                for other in valid
            )
            if not is_dominated:
                raw_front.append(cand)

        # Deduplicate exact-tie objective points per paradigm, keeping the minimal-resource representative
        best_by_key: Dict[Tuple[Tuple[float, float, float], str], EvaluationRecord] = {}
        for rec in raw_front:
            key = (rec.objectives, rec.genome.paradigm)
            cur = best_by_key.get(key)
            if cur is None or self._cleaner_tiebreak(rec, cur):
                best_by_key[key] = rec

        front = list(best_by_key.values())
        front.sort(key=lambda r: (r.objectives[0], r.objectives[1], r.objectives[2]), reverse=True)
        return front

    @staticmethod
    def _cleaner_tiebreak(a: EvaluationRecord, b: EvaluationRecord) -> bool:
        ka = (
            a.genome.side_threads,
            a.genome.side_regs_per_thread,
            a.genome.side_smem_bytes,
            a.static_audit.intrusiveness_score,
            a.genome.generation,
        )
        kb = (
            b.genome.side_threads,
            b.genome.side_regs_per_thread,
            b.genome.side_smem_bytes,
            b.static_audit.intrusiveness_score,
            b.genome.generation,
        )
        return ka < kb

    def hypervolume(self) -> float:
        front = self.pareto_front()
        return compute_hypervolume_3d([r.objectives for r in front])

    def reevaluate_all(self, evaluator: SingleGpuEvaluator) -> Dict[str, int]:
        """Re-evaluate all archived genomes after Meta-RSI admits a new adversarial torture test."""
        old_valid = len(self.valid_records())
        genomes = [r.genome for r in self.records.values()]
        self.records.clear()
        self.niches.clear()
        for g in genomes:
            rec = evaluator.evaluate(g)
            self.add(rec)
        new_valid = len(self.valid_records())
        return {
            "reevaluated": len(genomes),
            "valid_before": old_valid,
            "valid_after": new_valid,
            "exposed_champions": max(0, old_valid - new_valid),
        }

    def all_records(self) -> List[EvaluationRecord]:
        return list(self.records.values())

    def top_k_for_parents(self, k: int = 8) -> List[EvaluationRecord]:
        """Return diverse parent pool mixing Pareto front + best niche elites."""
        seen: set[str] = set()
        pool: List[EvaluationRecord] = []

        for r in self.pareto_front():
            if r.genome_id not in seen:
                pool.append(r)
                seen.add(r.genome_id)

        niche_sorted = sorted(
            self.niches.values(),
            key=lambda r: (r.passed_hard_gates, r.progress_score),
            reverse=True,
        )
        for r in niche_sorted:
            if r.genome_id not in seen:
                pool.append(r)
                seen.add(r.genome_id)
            if len(pool) >= k:
                break
        return pool[:k]

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_evaluated": len(self.records),
            "valid_count": len(self.valid_records()),
            "hypervolume": self.hypervolume(),
            "pareto_front_ids": [r.genome_id for r in self.pareto_front()],
            "niches": {f"{k[0]}::{k[1]}": v.genome_id for k, v in self.niches.items()},
            "records": [r.to_dict() for r in self.records.values()],
            "history": self.history,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
