"""加权和遗传算法（Weighted-sum GA）。

原理与计算步骤：
1) 初始化种群 P，个体为设备控制向量 x。
2) 用加权标量目标打分：
     score(x)=0.55*mean_sat + 0.30*min_sat + 0.15*geo_mean_sat。
3) 概率选择父代（按适应度归一化）。
4) 连续交叉（线性混合）产生子代，再用高斯扰动做变异。
5) 精英保留：保留当前最优个体进入下一代，迭代到 max_gen。
6) 输出最高 score 的个体。

该方法易实现、速度快，但受权重设定影响较大，难覆盖完整多目标前沿。

参考文献：
- Holland, J. H. (1975). Adaptation in Natural and Artificial Systems.
    https://press.umich.edu/Books/A/Adaptation-in-Natural-and-Artificial-Systems2
- Goldberg, D. E. (1989). Genetic Algorithms in Search, Optimization and Machine Learning.
    https://doi.org/10.5555/534133
- Miettinen, K. (1999). Nonlinear Multiobjective Optimization (weighted-sum scalarization).
    https://doi.org/10.1007/978-1-4615-5563-6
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
