"""HHO 求解器（Harris Hawks Optimization, 2019）。

原理与计算步骤：
1) 初始化鹰群位置，选当前最优“兔子”解 rabbit。
2) 计算逃逸能量 E = E1 * E0，E1 随迭代线性衰减。
3) 若 |E|>=1：执行探索更新（围绕随机鹰位置扩散）。
4) 若 |E|<1：执行开发更新（围绕 rabbit 进行围捕收缩）。
5) 每次更新后裁剪边界并重评估，刷新 rabbit。
6) 迭代结束输出 rabbit。

HHO 是 2019 年后较常见的群智能算法，适合与 NSGA 系列做新方法对照。

参考文献：
- Heidari, A. A., et al. (2019). Harris hawks optimization.
    https://doi.org/10.1016/j.future.2019.02.028
- Meraihi, Y., et al. (2021). A comprehensive survey of swarm optimization algorithms.
    https://doi.org/10.1007/s10462-021-10052-y
- Abdel-Basset, M., et al. (2020). HHO variants and applications: A review.
    https://doi.org/10.1016/j.asoc.2020.106126
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from core.scenario import DynamicScenario
from solvers.scalar_metaheuristic_base import ScalarMetaheuristicSolver


class HHOSolver(ScalarMetaheuristicSolver):
    """Harris Hawks Optimization (Heidari et al., 2019)."""

    def __init__(self, hawk_count: int = 24, max_iter: int = 45, random_seed: int = 2026):
        super().__init__("HHO(2019)", random_seed=random_seed)
        self.hawk_count = int(hawk_count)
        self.max_iter = int(max_iter)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._empty_result(scenario)

        self._reset_cache()
        rng = np.random.default_rng(self.random_seed)
        lows, highs = self._bounds_arrays(scenario)
        dim = len(lows)

        hawks = np.array([self._random_solution(rng, lows, highs) for _ in range(self.hawk_count)])
        scores = np.array([self._score_vector(scenario, h, lows, highs)[0] for h in hawks])
        best_idx = int(np.argmax(scores))
        rabbit = hawks[best_idx].copy()
        rabbit_score, rabbit_sats = self._score_vector(scenario, rabbit, lows, highs)

        for t in range(self.max_iter):
            E1 = 2.0 * (1.0 - (t + 1) / self.max_iter)
            mean_pos = np.mean(hawks, axis=0)

            for i in range(self.hawk_count):
                E0 = 2.0 * rng.random() - 1.0
                escaping_energy = E1 * E0
                q = rng.random()
                r = rng.random()

                if abs(escaping_energy) >= 1.0:
                    rand_hawk = hawks[rng.integers(0, self.hawk_count)]
                    hawks[i] = rand_hawk - q * np.abs(rand_hawk - 2.0 * r * hawks[i])
                else:
                    if q >= 0.5:
                        hawks[i] = rabbit - escaping_energy * np.abs(rabbit - hawks[i])
                    else:
                        hawks[i] = (rabbit - mean_pos) - escaping_energy * np.abs(2.0 * r * rabbit - hawks[i])

                hawks[i] = self._clip(hawks[i], lows, highs)
                score, sats = self._score_vector(scenario, hawks[i], lows, highs)
                if score > rabbit_score:
                    rabbit = hawks[i].copy()
                    rabbit_score = score
                    rabbit_sats = sats.copy()

        return self._build_result(scenario, rabbit, rabbit_sats)
