"""多次重启的 NSGA-II 求解器（quality-first 版本）。

核心思想：对 NSGA-II 进行多次不同随机种子重启，并选择质量更高的解。
通过重启降低陷入局部最优的风险，通常提升最差用户保障与解稳定性。
"""

from typing import Dict, Any, Optional

import numpy as np

from core.scenario import DynamicScenario
from solvers.base_solver import BaseSolver
from solvers.nsga2_quantity_first_solver import NSGA2Solver


class RestartedNSGA2Solver(BaseSolver):
    """重启增强版 NSGA-II：多次随机重启后选择最优解。"""

    def __init__(
        self,
        pop_size: int = 40,
        max_gen: int = 80,
        restarts: int = 3,
        base_seed: Optional[int] = 2026,
    ):
        super().__init__("nsga2-qualityFirst")
        self.pop_size = max(2, int(pop_size))
        self.max_gen = max(1, int(max_gen))
        self.restarts = max(1, int(restarts))
        self.base_seed = base_seed

    @staticmethod
    def _score(result: Dict[str, Any]) -> float:
        """与原 NSGA 选解口径一致：均值与最差用户各占 50%。"""
        return 0.5 * float(result["avg_satisfaction"]) + 0.5 * float(
            result["min_satisfaction"]
        )

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._format_result(np.array([]), {}, self.name)

        old_state = np.random.get_state()
        best_result = None
        best_score = -np.inf

        try:
            for i in range(self.restarts):
                if self.base_seed is not None:
                    np.random.seed(self.base_seed + i)

                solver = NSGA2Solver(pop_size=self.pop_size, max_gen=self.max_gen)
                result = solver.solve(scenario)
                score = self._score(result)

                if score > best_score:
                    best_score = score
                    best_result = result
        finally:
            np.random.set_state(old_state)

        if best_result is None:
            fallback = NSGA2Solver(pop_size=self.pop_size, max_gen=self.max_gen).solve(
                scenario
            )
            fallback["method"] = self.name
            fallback["restart_count"] = self.restarts
            fallback["selection_score"] = self._score(fallback)
            return fallback

        best_result["method"] = self.name
        best_result["restart_count"] = self.restarts
        best_result["selection_score"] = float(best_score)
        return best_result
