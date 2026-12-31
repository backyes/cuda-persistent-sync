"""Multi-Island MAP-Elites Archive with AdaEvolve 3-Tier Adaptive Controller & ShinkaEvolve Sampling.

Synthesizes:
- UC Berkeley AdaEvolve (arXiv:2602.20133, Ch. 6.2):
  * Unified normalized improvement accumulation G_t^(k) = rho * G_{t-1}^(k) + (1-rho) * (delta_t^(k))^2
  * L1 intra-island adaptive exploration intensity I_t^(k) = I_min + (I_max - I_min) / (1 + sqrt(G_t^(k) + eps))
  * L2 globally-normalized cross-island UCB bandit + dynamic island spawning on stagnation
  * L3 global stagnation detection triggering System-2 Meta-Guidance
- Sakana AI ShinkaEvolve (ICLR 2026, Ch. 6.1):
  * Stepping-stone parent sampling combining fitness rank & offspring scarcity + diverse inspirations
- OpenEvolve (Ch. 6.2):
  * Independent global absolute-best & Pareto frontier tracker immune to island eviction
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

from rsi.engine.archive import ParetoMapElitesArchive, compute_hypervolume_3d
from rsi.eval.evaluator import EvaluationRecord, SingleGpuEvaluator
from rsi.interface import SearchStrategySpec


@dataclass
class IslandState:
    island_id: int
    records: Dict[str, EvaluationRecord] = field(default_factory=dict)
    niches: Dict[Tuple[str, str], EvaluationRecord] = field(default_factory=dict)
    offspring_count: Dict[str, int] = field(default_factory=dict)
    local_best_score: float = 0.0
    g_signal: float = 0.0  # AdaEvolve G_t^(k)
    ucb_reward_sum: float = 0.0
    ucb_pulls: int = 0
    stagnant_steps: int = 0


class MultiIslandAdaEvolveArchive(ParetoMapElitesArchive):
    """Multi-island archive extending ParetoMapElitesArchive with AdaEvolve L1/L2/L3 control."""

    def __init__(
        self,
        strategy: Optional[SearchStrategySpec] = None,
        *,
        max_islands: int = 6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.strategy = strategy or SearchStrategySpec()
        self.max_islands = max_islands
        self.rng = random.Random(seed)
        self.islands: List[IslandState] = [
            IslandState(island_id=i) for i in range(self.strategy.num_islands)
        ]
        self.total_island_pulls: int = 0
        self.global_best_score: float = 0.0
        self.global_best_record: Optional[EvaluationRecord] = None
        self.system2_triggers: int = 0
        self.dynamic_islands_spawned: int = 0
        self.migrations_performed: int = 0
        self._genome_to_island: Dict[str, int] = {}

    def apply_strategy(self, new_strategy: SearchStrategySpec) -> None:
        """Hot-swap EvoX-evolved search strategy while preserving existing island populations."""
        self.strategy = new_strategy
        while len(self.islands) < min(self.max_islands, new_strategy.num_islands):
            self._spawn_island()

    def _spawn_island(self) -> IslandState:
        new_id = len(self.islands)
        isl = IslandState(island_id=new_id)
        # Seed new island with 1 diverse Pareto or elite stepping stone if available
        front = self.pareto_front()
        if front:
            donor = self.rng.choice(front)
            isl.records[donor.genome_id] = donor
            isl.niches[donor.genome.niche_key()] = donor
            isl.local_best_score = donor.progress_score
        self.islands.append(isl)
        self.dynamic_islands_spawned += 1
        return isl

    def select_island_ucb(self) -> int:
        """AdaEvolve L2: Select island via globally-normalized UCB1 bandit."""
        self.total_island_pulls += 1
        # Pull unvisited islands first
        for isl in self.islands:
            if isl.ucb_pulls == 0 and len(isl.records) > 0:
                return isl.island_id

        best_id = 0
        best_ucb = -1e9
        c = self.strategy.ucb_c
        for isl in self.islands:
            if not isl.records:
                continue
            mean_r = isl.ucb_reward_sum / max(1, isl.ucb_pulls)
            bonus = c * math.sqrt(math.log(self.total_island_pulls + 1.0) / max(1, isl.ucb_pulls))
            score = mean_r + bonus
            if score > best_ucb:
                best_ucb = score
                best_id = isl.island_id
        return best_id

    def island_exploration_intensity(self, island_id: int) -> float:
        """AdaEvolve L1: Compute adaptive exploration intensity I_t^(k) from G_t^(k)."""
        isl = self.islands[island_id]
        s = self.strategy
        return s.explore_min + (s.explore_max - s.explore_min) / (
            1.0 + math.sqrt(isl.g_signal + 1e-6)
        )

    def check_global_stagnation(self) -> bool:
        """AdaEvolve L3: True if all populated islands are stagnant (triggers System-2 Meta-Guidance)."""
        populated = [isl for isl in self.islands if isl.records]
        if not populated:
            return False
        all_stagnant = all(
            isl.g_signal < self.strategy.stagnation_threshold and isl.stagnant_steps >= 4
            for isl in populated
        )
        if all_stagnant:
            self.system2_triggers += 1
            # Dynamically spawn a fresh island if below max_islands
            if len(self.islands) < self.max_islands:
                self._spawn_island()
            # Reset stagnation counters after L3 intervention
            for isl in populated:
                isl.stagnant_steps = 0
        return all_stagnant

    def add_to_island(
        self, record: EvaluationRecord, island_id: int, *, parent_id: Optional[str] = None
    ) -> Tuple[bool, float]:
        """Insert candidate into both global archive and target island, updating AdaEvolve G(t) & UCB."""
        island_id = island_id % len(self.islands)
        improved, delta_hv = super().add(record)
        self._genome_to_island[record.genome_id] = island_id

        isl = self.islands[island_id]
        isl.records[record.genome_id] = record
        isl.ucb_pulls += 1
        if parent_id:
            isl.offspring_count[parent_id] = isl.offspring_count.get(parent_id, 0) + 1

        niche = record.genome.niche_key()
        cur = isl.niches.get(niche)
        if cur is None or self._is_better_for_niche(record, cur):
            isl.niches[niche] = record

        # Update AdaEvolve L1 normalized improvement signal G_t^(k)
        f_new = record.progress_score
        f_local = isl.local_best_score
        delta_local = max(0.0, (f_new - f_local) / max(0.25, f_local))
        rho = self.strategy.ada_rho
        isl.g_signal = rho * isl.g_signal + (1.0 - rho) * (delta_local ** 2)

        if f_new > isl.local_best_score + 1e-6 or delta_hv > 0.0:
            # Globally-normalized reward for L2 UCB bandit (prevents weak-island budget theft)
            global_denom = max(1.0, self.global_best_score)
            global_r = max(0.0, (f_new - f_local) / global_denom) + (delta_hv * 10.0)
            isl.ucb_reward_sum += global_r
            isl.local_best_score = max(isl.local_best_score, f_new)
            isl.stagnant_steps = 0
        else:
            isl.stagnant_steps += 1

        # Independent Global Best Tracker (OpenEvolve safeguard against overwrite)
        if f_new > self.global_best_score:
            self.global_best_score = f_new
            self.global_best_record = record

        return improved, delta_hv

    def sample_parent_and_inspirations(
        self, island_id: int
    ) -> Tuple[EvaluationRecord, List[EvaluationRecord]]:
        """ShinkaEvolve stepping-stone weighted parent sampling + cross-island inspirations."""
        isl = self.islands[island_id % len(self.islands)]
        candidates = list(isl.records.values())
        if not candidates:
            candidates = self.all_records()

        # Sort by (passed_hard_gates, progress_score) descending to get fitness rank
        ranked = sorted(
            candidates,
            key=lambda r: (r.passed_hard_gates, r.progress_score),
            reverse=True,
        )
        alpha = self.strategy.fitness_rank_alpha
        beta = self.strategy.scarcity_beta
        explore = self.island_exploration_intensity(island_id % len(self.islands))

        # Higher exploration flattens fitness-rank preference & boosts offspring scarcity
        eff_alpha = max(0.2, alpha * (1.2 - explore))
        eff_beta = beta * (0.6 + explore)

        weights = []
        for idx, rec in enumerate(ranked, start=1):
            offspring = isl.offspring_count.get(rec.genome_id, 0)
            w = (idx ** (-eff_alpha)) * ((1.0 + offspring) ** (-eff_beta))
            weights.append(max(1e-4, w))

        parent = self.rng.choices(ranked, weights=weights, k=1)[0]

        # Sample diverse inspirations from Pareto front + other islands
        insp_pool = [
            r
            for r in (self.pareto_front() + list(self.niches.values()))
            if r.genome_id != parent.genome_id
        ]
        # Deduplicate pool
        uniq_insp = list({r.genome_id: r for r in insp_pool}.values())
        k = min(self.strategy.inspiration_count, len(uniq_insp))
        inspirations = self.rng.sample(uniq_insp, k=k) if k > 0 else []
        return parent, inspirations

    def migrate_ring(self) -> int:
        """Periodic ring migration copying top elite from island k to island (k+1) % M."""
        if len(self.islands) < 2:
            return 0
        moved = 0
        m = len(self.islands)
        migrants: List[Tuple[int, List[EvaluationRecord]]] = []
        for idx, isl in enumerate(self.islands):
            if not isl.records:
                continue
            top = sorted(
                isl.records.values(),
                key=lambda r: (r.passed_hard_gates, r.progress_score),
                reverse=True,
            )[: self.strategy.migration_count]
            migrants.append(((idx + 1) % m, top))

        for dst_idx, recs in migrants:
            dst = self.islands[dst_idx]
            for r in recs:
                if r.genome_id not in dst.records:
                    dst.records[r.genome_id] = r
                    niche = r.genome.niche_key()
                    cur = dst.niches.get(niche)
                    if cur is None or self._is_better_for_niche(r, cur):
                        dst.niches[niche] = r
                    dst.local_best_score = max(dst.local_best_score, r.progress_score)
                    moved += 1
        if moved > 0:
            self.migrations_performed += 1
        return moved

    def reevaluate_all(self, evaluator: SingleGpuEvaluator) -> Dict[str, int]:
        """Re-evaluate all archived genomes across all islands after RQGM suite update."""
        old_valid = len(self.valid_records())
        items = [
            (r.genome, self._genome_to_island.get(r.genome_id, 0))
            for r in self.records.values()
        ]
        self.records.clear()
        self.niches.clear()
        self.global_best_score = 0.0
        self.global_best_record = None
        for isl in self.islands:
            isl.records.clear()
            isl.niches.clear()
            isl.local_best_score = 0.0
            isl.g_signal = 0.0
            isl.stagnant_steps = 0

        for g, isl_id in items:
            rec = evaluator.evaluate(g)
            self.add_to_island(rec, isl_id)

        new_valid = len(self.valid_records())
        return {
            "reevaluated": len(items),
            "valid_before": old_valid,
            "valid_after": new_valid,
            "exposed_champions": max(0, old_valid - new_valid),
        }

    def population_descriptor(self) -> Dict[str, object]:
        """Structured state descriptor fed to EvoX Meta-Evolver to condition strategy updates."""
        front = self.pareto_front()
        paradigm_dist: Dict[str, int] = {}
        for r in self.valid_records():
            p = r.genome.paradigm
            paradigm_dist[p] = paradigm_dist.get(p, 0) + 1
        return {
            "total_evaluated": len(self.records),
            "valid_count": len(self.valid_records()),
            "pareto_size": len(front),
            "hypervolume": self.hypervolume(),
            "num_islands": len(self.islands),
            "island_g_signals": [round(i.g_signal, 5) for i in self.islands],
            "island_explore_intensities": [
                round(self.island_exploration_intensity(i.island_id), 3)
                for i in self.islands
            ],
            "system2_triggers": self.system2_triggers,
            "dynamic_islands_spawned": self.dynamic_islands_spawned,
            "migrations_performed": self.migrations_performed,
            "valid_paradigm_distribution": paradigm_dist,
        }
