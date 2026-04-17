"""粒子群优化（PSO）求解器。

原理与计算步骤：
1) 初始化粒子位置 x_i 与速度 v_i，并记录个体最优 pbest_i。
2) 在全体 pbest 中选全局最优 gbest。
3) 每轮按公式更新：
     v <- w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
     x <- x + v，并裁剪到设备边界。
4) 若新位置分数更好，则更新 pbest；若优于全局则更新 gbest。
5) 迭代 max_iter 后输出 gbest 对应解。

PSO 在连续控制问题中速度较快，适合作为与 NSGA 系列对比的强基线。

参考文献：
- Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization.
    https://doi.org/10.1109/ICNN.1995.488968
- Shi, Y., & Eberhart, R. (1998). A modified particle swarm optimizer.
    https://doi.org/10.1109/ICEC.1998.699146
- Clerc, M., & Kennedy, J. (2002). The particle swarm explosion, stability, and convergence.
    https://doi.org/10.1109/4235.985692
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
