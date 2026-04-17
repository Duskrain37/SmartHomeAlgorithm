"""多次重启的 NSGA-II 求解器（quality-first 版本）。

原理与计算步骤：
1) 设定重启次数 R 与种群/代数预算。
2) 对 r=1..R：使用不同随机种子运行一次完整 NSGA-II。
3) 每次运行结束后，计算单次结果质量分：
     score = 0.5 * avg_satisfaction + 0.5 * min_satisfaction。
4) 从 R 次结果中选择 score 最大者作为最终输出。
5) 若异常导致无有效结果，则回退到一次标准 NSGA-II 解。

该方法属于 multi-start 框架，核心是用多次随机初始化提升全局搜索鲁棒性。

参考文献：
- Martí, R., et al. (2018). Multi-start methods.
    https://doi.org/10.1007/978-1-4939-6530-4_11
- Luby, M., et al. (1993). Optimal speedup of Las Vegas algorithms.
    https://doi.org/10.1016/0022-0000(93)90029-9
- Deb, K., et al. (2002). NSGA-II.
    https://doi.org/10.1109/4235.996017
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
