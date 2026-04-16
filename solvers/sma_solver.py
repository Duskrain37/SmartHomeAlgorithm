"""SMA 求解器（Slime Mould Algorithm, 2020）。

核心思想：利用适应度驱动的权重更新模拟黏菌觅食行为，实现自适应搜索。
在非线性问题中有较好探索能力，但参数与随机性会影响稳定性。
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from core.scenario import DynamicScenario
from solvers.scalar_metaheuristic_base import ScalarMetaheuristicSolver


class SMASolver(ScalarMetaheuristicSolver):
    """Slime Mould Algorithm (Li et al., 2020)."""

    def __init__(self, agent_count: int = 24, max_iter: int = 45, random_seed: int = 2026):
        super().__init__("SMA(2020)", random_seed=random_seed)
        self.agent_count = int(agent_count)
        self.max_iter = int(max_iter)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._empty_result(scenario)

        self._reset_cache()
        rng = np.random.default_rng(self.random_seed)
        lows, highs = self._bounds_arrays(scenario)
        dim = len(lows)

        agents = np.array([self._random_solution(rng, lows, highs) for _ in range(self.agent_count)])
        best = agents[0].copy()
        best_score, best_sats = self._score_vector(scenario, best, lows, highs)

        for t in range(self.max_iter):
            scored = [(self._score_vector(scenario, a, lows, highs)[0], idx) for idx, a in enumerate(agents)]
            scored.sort(reverse=True, key=lambda x: x[0])
            fitness = np.array([s for s, _ in scored], dtype=float)
            order = [idx for _, idx in scored]
            agents = agents[order]

            cur_best_score = fitness[0]
            cur_worst_score = fitness[-1]
            if cur_best_score > best_score:
                best = agents[0].copy()
                best_score, best_sats = self._score_vector(scenario, best, lows, highs)

            a = np.arctanh(max(1e-8, 1 - (t + 1) / self.max_iter))
            b = 1 - (t + 1) / self.max_iter

            denom = (cur_best_score - cur_worst_score) + 1e-12
            weights = 1.0 + rng.random(self.agent_count) * np.log10((cur_best_score - fitness) / denom + 1.0)

            for i in range(self.agent_count):
                p = np.tanh(abs(fitness[i] - best_score))
                vb = rng.uniform(-a, a, size=dim)
                vc = rng.uniform(-b, b, size=dim)
                if rng.random() < p:
                    j, k = rng.integers(0, self.agent_count, size=2)
                    agents[i] = best + vb * (weights[i] * agents[j] - agents[k])
                else:
                    agents[i] = vc * agents[i]
                agents[i] = self._clip(agents[i], lows, highs)

        return self._build_result(scenario, best, best_sats)
