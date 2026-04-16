"""模拟退火（Simulated Annealing）求解器。

核心思想：通过温度逐步下降控制“以一定概率接受劣解”，避免早期陷入局部最优。
单解轨迹法实现简单，对参数（初温/降温率）较敏感。
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from core.scenario import DynamicScenario
from solvers.scalar_metaheuristic_base import ScalarMetaheuristicSolver


class SimulatedAnnealingSolver(ScalarMetaheuristicSolver):
    """模拟退火（SA）基线。"""

    def __init__(self, max_iter: int = 900, t0: float = 1.0, alpha: float = 0.992, step_ratio: float = 0.06, random_seed: int = 2026):
        super().__init__("模拟退火", random_seed=random_seed)
        self.max_iter = int(max_iter)
        self.t0 = float(t0)
        self.alpha = float(alpha)
        self.step_ratio = float(step_ratio)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._empty_result(scenario)

        self._reset_cache()
        rng = np.random.default_rng(self.random_seed)
        lows, highs = self._bounds_arrays(scenario)
        span = highs - lows

        current = self._random_solution(rng, lows, highs)
        current_score, current_sats = self._score_vector(scenario, current, lows, highs)
        best = current.copy()
        best_score = current_score
        best_sats = current_sats.copy()

        temp = self.t0
        for _ in range(self.max_iter):
            proposal = current + rng.normal(0.0, self.step_ratio, size=len(current)) * span
            proposal = self._clip(proposal, lows, highs)
            p_score, p_sats = self._score_vector(scenario, proposal, lows, highs)

            accept = p_score >= current_score
            if (not accept) and temp > 1e-10:
                prob = np.exp((p_score - current_score) / temp)
                accept = rng.random() < prob

            if accept:
                current = proposal
                current_score = p_score
                current_sats = p_sats

            if current_score > best_score:
                best = current.copy()
                best_score = current_score
                best_sats = current_sats.copy()

            temp *= self.alpha

        return self._build_result(scenario, best, best_sats)
