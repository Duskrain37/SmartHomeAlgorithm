"""SMA 求解器（Slime Mould Algorithm, 2020）。

原理与计算步骤：
1) 初始化黏菌个体位置并按适应度排序。
2) 依据“最佳/最差适应度差”构造自适应权重 w_i。
3) 计算接近概率 p_i=tanh(|fit_i-fit_best|)，平衡探索/开发。
4) 以 p_i 决定是向最优解邻域靠拢还是执行收缩漂移更新。
5) 更新后裁剪边界并重新评估，循环至 max_iter。
6) 输出全局最佳个体。

SMA 属于 2020 年提出的新型群智能策略，具有较强自适应搜索特征。

参考文献：
- Li, S., et al. (2020). Slime mould algorithm.
    https://doi.org/10.1016/j.future.2020.03.055
- Meraihi, Y., et al. (2021). Swarm intelligence survey.
    https://doi.org/10.1007/s10462-021-10052-y
- Abdollahzadeh, B., et al. (2022). Recent nature-inspired optimizers review.
    https://doi.org/10.1016/j.knosys.2022.108779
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
