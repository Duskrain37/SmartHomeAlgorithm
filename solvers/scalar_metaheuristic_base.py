"""单目标元启发式求解公共基类。

职责与计算步骤：
1) 提供边界数组与 clip 操作，保证候选解始终可行。
2) 提供候选解缓存评估，避免重复调用场景代价函数。
3) 统一标量评分：
     score = 0.55*mean_sat + 0.30*min_sat + 0.15*geo_mean_sat。
4) 提供空场景回退结果与通用结果构造，减少各算法重复代码。
5) 子类仅需实现“生成候选并迭代更新”的搜索策略。

该基类对应“算法骨架 + 可复用算子”的工程化实现方式。

参考文献：
- Talbi, E.-G. (2009). Metaheuristics: From Design to Implementation.
    https://doi.org/10.1002/9780470496910
- Luke, S. (2013). Essentials of Metaheuristics.
    https://cs.gmu.edu/~sean/book/metaheuristics/
- Pitzer, E., & Affenzeller, M. (2012). A comprehensive survey on fitness landscape analysis.
    https://doi.org/10.1007/s10462-012-9347-2
"""

from __future__ import annotations

from typing import Dict, Any, Tuple

import numpy as np

from core.scenario import DynamicScenario
from solvers.base_solver import BaseSolver


class ScalarMetaheuristicSolver(BaseSolver):
    """单目标元启发式求解基类：统一评分、边界处理与结果格式化。"""

    def __init__(self, name: str, random_seed: int = 2026):
        super().__init__(name)
        self.random_seed = int(random_seed)
        self._cache: Dict[Tuple[float, ...], Tuple[float, np.ndarray]] = {}

    def _reset_cache(self) -> None:
        self._cache.clear()

    def _cache_key(self, vec: np.ndarray) -> Tuple[float, ...]:
        return tuple(np.round(np.asarray(vec, dtype=float), 8))

    def _bounds_arrays(self, scenario: DynamicScenario) -> Tuple[np.ndarray, np.ndarray]:
        bounds = scenario.get_device_bounds()
        lows = np.array([b[0] for b in bounds], dtype=float)
        highs = np.array([b[1] for b in bounds], dtype=float)
        return lows, highs

    def _clip(self, vec: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(vec, dtype=float), lows, highs)

    def _random_solution(self, rng: np.random.Generator, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
        return rng.uniform(lows, highs)

    def _score_vector(
        self,
        scenario: DynamicScenario,
        vec: np.ndarray,
        lows: np.ndarray,
        highs: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        vec = self._clip(vec, lows, highs)
        key = self._cache_key(vec)
        cached = self._cache.get(key)
        if cached is not None:
            return cached[0], cached[1].copy()

        sats = scenario.evaluate_solution_vector(vec)
        if sats.size == 0:
            score = 0.0
        else:
            mean_sat = float(np.mean(sats))
            min_sat = float(np.min(sats))
            geo_sat = float(np.exp(np.mean(np.log(np.clip(sats, 1e-10, 1.0)))))
            score = 0.55 * mean_sat + 0.30 * min_sat + 0.15 * geo_sat

        self._cache[key] = (score, sats.copy())
        return score, sats

    def _empty_result(self, scenario: DynamicScenario) -> Dict[str, Any]:
        lows, highs = self._bounds_arrays(scenario)
        center = (lows + highs) / 2.0
        return self._format_result(center, {}, self.name)

    def _build_result(self, scenario: DynamicScenario, solution: np.ndarray, sats: np.ndarray) -> Dict[str, Any]:
        sats_dict = {uid: float(s) for uid, s in zip(scenario.get_active_users(), sats)}
        return self._format_result(solution, sats_dict, self.name)
