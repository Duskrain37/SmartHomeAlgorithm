"""粒子群优化（PSO）求解器。

核心思想：粒子在个体历史最优与群体最优引导下更新速度与位置进行搜索。
连续变量问题中收敛较快，但在复杂约束和多峰场景可能早熟收敛。
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from core.scenario import DynamicScenario
from solvers.scalar_metaheuristic_base import ScalarMetaheuristicSolver


class PSOSolver(ScalarMetaheuristicSolver):
    """粒子群优化（PSO）基线。"""

    def __init__(self, swarm_size: int = 24, max_iter: int = 45, w: float = 0.72, c1: float = 1.45, c2: float = 1.45, random_seed: int = 2026):
        super().__init__("粒子群优化", random_seed=random_seed)
        self.swarm_size = int(swarm_size)
        self.max_iter = int(max_iter)
        self.w = float(w)
        self.c1 = float(c1)
        self.c2 = float(c2)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._empty_result(scenario)

        self._reset_cache()
        rng = np.random.default_rng(self.random_seed)
        lows, highs = self._bounds_arrays(scenario)
        dim = len(lows)

        x = np.array([self._random_solution(rng, lows, highs) for _ in range(self.swarm_size)])
        span = highs - lows
        v = rng.uniform(-0.1 * span, 0.1 * span, size=(self.swarm_size, dim))

        pbest = x.copy()
        pbest_scores = np.array([self._score_vector(scenario, xi, lows, highs)[0] for xi in x])
        g_idx = int(np.argmax(pbest_scores))
        gbest = pbest[g_idx].copy()
        gbest_score, gbest_sats = self._score_vector(scenario, gbest, lows, highs)

        for _ in range(self.max_iter):
            r1 = rng.random((self.swarm_size, dim))
            r2 = rng.random((self.swarm_size, dim))
            v = self.w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (gbest - x)
            x = self._clip(x + v, lows, highs)

            for i in range(self.swarm_size):
                score, sats = self._score_vector(scenario, x[i], lows, highs)
                if score > pbest_scores[i]:
                    pbest_scores[i] = score
                    pbest[i] = x[i].copy()
                if score > gbest_score:
                    gbest_score = score
                    gbest = x[i].copy()
                    gbest_sats = sats.copy()

        return self._build_result(scenario, gbest, gbest_sats)
