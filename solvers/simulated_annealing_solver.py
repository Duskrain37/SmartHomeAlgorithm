"""模拟退火（Simulated Annealing）求解器。

原理与计算步骤：
1) 初始化解 x 与温度 T0，记录当前最优 best。
2) 生成邻域候选 x'（高斯扰动并边界裁剪）。
3) 计算分差 Δ = score(x') - score(x)。
4) 若 Δ>=0 则接受；否则以概率 exp(Δ/T) 接受劣解。
5) 更新全局最优并按 T <- alpha*T 降温。
6) 达到迭代上限后输出 best。

SA 的优势是可通过“受控接受劣解”跳出局部最优，适合作为单解轨迹对照方法。

参考文献：
- Kirkpatrick, S., et al. (1983). Optimization by Simulated Annealing.
    https://doi.org/10.1126/science.220.4598.671
- Metropolis, N., et al. (1953). Equation of state calculations by fast computing machines.
    https://doi.org/10.1063/1.1699114
- Černý, V. (1985). Thermodynamical approach to the traveling salesman problem.
    https://doi.org/10.1007/BF01582109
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
