"""Relational SQLite lineage store with recursive CTE queries, warm-start, and RLVR trajectory export.

Directly adopts:
- Meta KernelEvolve (ISCA 2026, Ch. 0.2): Decoupled relational metadata table + object
  artifacts enabling atomic per-node checkpointing, SQL recursive CTE sibling failure
  queries, and cross-session warm-start exemplar retrieval.
- CommEvolve (Sec. 4.11.4): Extended schema indexing gpu_profile, paradigm, sm_partition,
  pareto_vec, root_cause_tag, is_deadlock, and canonical fingerprint.
- Dual-Speed Hybrid RSI (Sec. 4.10 / Ch. 6.4): Exports verified (diagnosis -> hypothesis
  -> patch -> reward) trajectories in RLVR-ready JSONL for future L3 parameter consolidation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional

from rsi.interface import LineageStoreProtocol


class SqliteLineageStore(LineageStoreProtocol):
    """Persistent SQLite-backed lineage & trajectory database (pure stdlib sqlite3)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS nodes (
                genome_id TEXT PRIMARY KEY,
                parent_id TEXT,
                island_id INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                gpu_profile TEXT NOT NULL,
                paradigm TEXT NOT NULL,
                sm_partition TEXT NOT NULL,
                passed_hard_gates INTEGER NOT NULL,
                is_deadlock INTEGER NOT NULL,
                root_cause_tag TEXT NOT NULL,
                progress_score REAL NOT NULL,
                obj_lat REAL NOT NULL,
                obj_main REAL NOT NULL,
                obj_res REAL NOT NULL,
                fingerprint TEXT NOT NULL,
                operator_used TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                genome_json TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_profile_gates
                ON nodes(gpu_profile, passed_hard_gates, progress_score DESC);
            CREATE INDEX IF NOT EXISTS idx_nodes_fingerprint ON nodes(fingerprint);

            CREATE TABLE IF NOT EXISTS rlvr_trajectories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_id TEXT NOT NULL,
                parent_id TEXT,
                generation INTEGER NOT NULL,
                gpu_profile TEXT NOT NULL,
                operator_used TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                parent_causes_json TEXT NOT NULL,
                child_causes_json TEXT NOT NULL,
                reward REAL NOT NULL,
                passed_hard_gates INTEGER NOT NULL,
                delta_hv REAL NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def record_node(
        self,
        record: Any,
        island_id: int,
        fingerprint: str,
        artifact_path: str = "",
    ) -> None:
        g = record.genome
        parent_id = g.parent_ids[0] if g.parent_ids else None
        is_deadlock = int(any(not tr.passed and tr.status == "DEADLOCK" for tr in record.torture_results))
        primary_cause = record.failed_root_causes[0] if record.failed_root_causes else "NONE"
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO nodes (
                genome_id, parent_id, island_id, generation, gpu_profile,
                paradigm, sm_partition, passed_hard_gates, is_deadlock,
                root_cause_tag, progress_score, obj_lat, obj_main, obj_res,
                fingerprint, operator_used, hypothesis, genome_json, artifact_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.genome_id,
                parent_id,
                island_id,
                g.generation,
                record.gpu_profile_name,
                g.paradigm,
                g.sm_partition_mode,
                int(record.passed_hard_gates),
                is_deadlock,
                primary_cause,
                record.progress_score,
                record.objectives[0],
                record.objectives[1],
                record.objectives[2],
                fingerprint,
                g.operator_used,
                g.hypothesis,
                json.dumps(g.to_dict(), sort_keys=True),
                artifact_path,
                time.time(),
            ),
        )
        self._conn.commit()

    def record_trajectory(
        self,
        *,
        child_record: Any,
        parent_record: Optional[Any],
        delta_hv: float,
    ) -> None:
        """Persist a verified RLVR/SFT trajectory tuple for future L3 slow-loop distillation."""
        parent_causes = parent_record.failed_root_causes if parent_record else []
        child_causes = child_record.failed_root_causes
        # Verifiable reward: +1 for hard-gate pass, bonus for HV gain, partial credit for fixing deadlocks
        fixed_count = max(0, len(parent_causes) - len(child_causes))
        reward = (
            (1.0 if child_record.passed_hard_gates else 0.0)
            + min(1.0, delta_hv * 20.0)
            + 0.15 * fixed_count
            - (0.3 if child_record.failed_root_causes and not parent_causes else 0.0)
        )
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO rlvr_trajectories (
                child_id, parent_id, generation, gpu_profile, operator_used,
                hypothesis, parent_causes_json, child_causes_json,
                reward, passed_hard_gates, delta_hv, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                child_record.genome_id,
                parent_record.genome_id if parent_record else None,
                child_record.genome.generation,
                child_record.gpu_profile_name,
                child_record.genome.operator_used,
                child_record.genome.hypothesis,
                json.dumps(parent_causes),
                json.dumps(child_causes),
                round(reward, 5),
                int(child_record.passed_hard_gates),
                delta_hv,
                time.time(),
            ),
        )
        self._conn.commit()

    def query_sibling_failures(self, parent_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Query failed sibling attempts under the same parent so Proposer avoids repeating dead ends."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT genome_id, paradigm, root_cause_tag, operator_used, hypothesis
            FROM nodes
            WHERE parent_id = ? AND passed_hard_gates = 0
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (parent_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def query_ancestry_cte(self, genome_id: str, max_depth: int = 10) -> List[Dict[str, Any]]:
        """SQL recursive CTE retrieving ancestor lineage chain without full-graph load."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            WITH RECURSIVE ancestry(gid, pid, paradigm, score, cause, depth) AS (
                SELECT genome_id, parent_id, paradigm, progress_score, root_cause_tag, 0
                FROM nodes WHERE genome_id = ?
                UNION ALL
                SELECT n.genome_id, n.parent_id, n.paradigm, n.progress_score, n.root_cause_tag, a.depth + 1
                FROM nodes n
                JOIN ancestry a ON n.genome_id = a.pid
                WHERE a.depth < ?
            )
            SELECT gid, pid, paradigm, score, cause, depth FROM ancestry ORDER BY depth ASC
            """,
            (genome_id, max_depth),
        ).fetchall()
        return [dict(r) for r in rows]

    def query_top_warmstart_exemplars(
        self, gpu_profile: str, limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Cross-session warm-start retrieval of top verified genomes for the target GPU profile."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT genome_id, paradigm, sm_partition, obj_lat, obj_main, obj_res, genome_json
            FROM nodes
            WHERE gpu_profile = ? AND passed_hard_gates = 1
            ORDER BY (obj_lat + obj_main + obj_res) DESC
            LIMIT ?
            """,
            (gpu_profile, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def export_rlvr_trajectories(self, out_jsonl: Path) -> int:
        """Export recorded RLVR trajectories to JSONL for offline slow-loop model consolidation."""
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        cur = self._conn.cursor()
        rows = cur.execute("SELECT * FROM rlvr_trajectories ORDER BY id ASC").fetchall()
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(dict(r)) + "\n")
        return len(rows)

    def count_nodes(self) -> int:
        cur = self._conn.cursor()
        row = cur.execute("SELECT COUNT(*) AS c FROM nodes").fetchone()
        return int(row["c"]) if row else 0

    def close(self) -> None:
        self._conn.close()
