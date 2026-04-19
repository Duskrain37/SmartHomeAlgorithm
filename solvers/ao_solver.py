"""AO 求解器（Aquila Optimizer, 2021）。

原理与计算步骤：
1) 初始化个体群与当前最优解 best。
2) 依据进度 progress=t/max_iter 分两阶段：前半探索、后半开发。
3) 探索阶段使用随机个体与群体均值进行大步更新。
4) 开发阶段围绕 best 与中心点做局部强化更新。
5) 每次更新后执行边界裁剪并刷新最优解。
6) 输出最终 best。

AO 是 2021 年提出的较新元启发式，特点是多策略切换，能实现探索与开发平衡。

参考文献：
- Abualigah, L., et al. (2021). Aquila optimizer: A novel meta-heuristic optimization algorithm.
    https://doi.org/10.1016/j.cie.2021.107250
- Yousri, D., et al. (2022). Improved Aquila optimizer variants: A review.
    https://doi.org/10.1016/j.asoc.2022.109335
- Meraihi, Y., et al. (2021). Swarm optimization survey.
    https://doi.org/10.1007/s10462-021-10052-y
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
