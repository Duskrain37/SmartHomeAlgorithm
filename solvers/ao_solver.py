"""AO 求解器（Aquila Optimizer, 2021）。

核心思想：模拟鹰类多种捕食策略，在全局探索和局部开发间分阶段切换。
实现简洁、搜索多样性较好，但在高噪声场景可能出现质量波动。
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from core.scenario import DynamicScenario
from solvers.scalar_metaheuristic_base import ScalarMetaheuristicSolver


class AOSolver(ScalarMetaheuristicSolver):
    """Aquila Optimizer (Abualigah et al., 2021)."""

    def __init__(self, agent_count: int = 24, max_iter: int = 45, random_seed: int = 2026):
        super().__init__("AO(2021)", random_seed=random_seed)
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
        center = (lows + highs) / 2.0
        best = agents[0].copy()
        best_score, best_sats = self._score_vector(scenario, best, lows, highs)

        for t in range(self.max_iter):
            progress = (t + 1) / self.max_iter
            mean_pos = np.mean(agents, axis=0)

            for i in range(self.agent_count):
                r1, r2 = rng.random(), rng.random()
                if progress < 0.5:
                    # exploration
                    if r1 < 0.5:
                        candidate = best * (1 - progress) + mean_pos * (r2 - progress)
                    else:
                        rand_agent = agents[rng.integers(0, self.agent_count)]
                        candidate = rand_agent + r2 * (mean_pos - rand_agent)
                else:
                    # exploitation
                    if r1 < 0.5:
                        candidate = best + r2 * (best - agents[i])
                    else:
                        candidate = best + (center - agents[i]) * (1 - progress) * (2 * r2 - 1)

                agents[i] = self._clip(candidate, lows, highs)
                score, sats = self._score_vector(scenario, agents[i], lows, highs)
                if score > best_score:
                    best = agents[i].copy()
                    best_score = score
                    best_sats = sats.copy()

        return self._build_result(scenario, best, best_sats)
