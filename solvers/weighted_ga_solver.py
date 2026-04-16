"""加权和遗传算法（Weighted-sum GA）。

核心思想：将多目标满意度压缩为单一加权评分，再用遗传算法优化该评分。
实现成本低、对比性强，但对权重敏感，难完整覆盖 Pareto 前沿。
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from core.scenario import DynamicScenario
from solvers.scalar_metaheuristic_base import ScalarMetaheuristicSolver


class WeightedGASolver(ScalarMetaheuristicSolver):
    """加权和遗传算法（经典基线）。"""

    def __init__(self, pop_size: int = 22, max_gen: int = 45, mutation_rate: float = 0.12, random_seed: int = 2026):
        super().__init__("加权遗传算法", random_seed=random_seed)
        self.pop_size = int(pop_size)
        self.max_gen = int(max_gen)
        self.mutation_rate = float(mutation_rate)

    def _crossover(self, rng: np.random.Generator, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        alpha = rng.uniform(0.2, 0.8, size=len(a))
        return alpha * a + (1.0 - alpha) * b

    def _mutate(self, rng: np.random.Generator, x: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
        span = highs - lows
        mask = rng.random(len(x)) < self.mutation_rate
        noise = rng.normal(0.0, 0.08, size=len(x)) * span
        out = x.copy()
        out[mask] = out[mask] + noise[mask]
        return self._clip(out, lows, highs)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._empty_result(scenario)

        self._reset_cache()
        rng = np.random.default_rng(self.random_seed)
        lows, highs = self._bounds_arrays(scenario)

        pop = np.array([self._random_solution(rng, lows, highs) for _ in range(self.pop_size)])
        best_vec = pop[0].copy()
        best_score, best_sats = self._score_vector(scenario, best_vec, lows, highs)

        for _ in range(self.max_gen):
            scores = np.array([self._score_vector(scenario, p, lows, highs)[0] for p in pop], dtype=float)
            elite_idx = int(np.argmax(scores))
            if scores[elite_idx] > best_score:
                best_score, best_sats = self._score_vector(scenario, pop[elite_idx], lows, highs)
                best_vec = pop[elite_idx].copy()

            shifted = scores - scores.min() + 1e-8
            probs = shifted / shifted.sum()

            new_pop = [best_vec.copy()]
            while len(new_pop) < self.pop_size:
                i, j = rng.choice(self.pop_size, size=2, replace=True, p=probs)
                child = self._crossover(rng, pop[i], pop[j])
                child = self._mutate(rng, child, lows, highs)
                new_pop.append(child)
            pop = np.array(new_pop)

        return self._build_result(scenario, best_vec, best_sats)
