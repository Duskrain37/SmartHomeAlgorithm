"""NSGA-II v2 求解器（热启动 + 联合目标评分）。

原理与计算步骤：
1) 热启动初始化：将平均法解、优先级法解、用户偏好解以及扰动解注入初始种群。
2) 目标扩展：除用户维度目标外，额外加入均值、加权均值、最差值与几何均值目标。
3) 按 NSGA-II 执行排序/选择/交叉/变异迭代。
4) 在第一前沿中计算最终选择分：
     select_score = 0.7*mean + 0.1*wmean + 0.1*min + 0.1*geo_mean。
5) 选择 select_score 最大解作为部署结果，同时输出缓存统计。

该版本相当于在经典 NSGA-II 上加入启发式先验与业务偏好重加权。

参考文献：
- Deb, K., et al. (2002). NSGA-II.
    https://doi.org/10.1109/4235.996017
- Krasnogor, N., & Smith, J. (2005). A tutorial for competent memetic algorithms.
    https://doi.org/10.1007/3-540-32394-7_3
- Coello Coello, C. A. (2006). Evolutionary multi-objective optimization: A historical view.
    https://doi.org/10.1109/MCI.2006.1597059
"""

from typing import Dict, Any, List

import numpy as np

from core.scenario import DynamicScenario
from solvers.average_solver import SimpleAverageSolver
from solvers.nsga2_quantity_first_solver import NSGA2Solver
from solvers.priority_solver import PrioritySolver


class NSGA2V2Solver(NSGA2Solver):
    """NSGA-II v2（均值优先）: 热启动 + 均值/公平性联合目标。"""

    def __init__(
        self,
        pop_size: int = 24,
        max_gen: int = 60,
        seed_baselines: bool = True,
    ):
        super().__init__(pop_size=pop_size, max_gen=max_gen)
        self.name = "NSGA-II v2"
        self.seed_baselines = seed_baselines

    def _build_user_preference_solution(
        self, scenario: DynamicScenario, user_id: str
    ) -> np.ndarray:
        values: List[float] = []
        for device_name in scenario.get_devices():
            device = scenario.get_device(device_name)
            # 中文注释：构造“用户偏好热启动解”时，支持按设备类型映射偏好
            pref = scenario.get_preference_for_device(user_id, device_name)
            if pref is None:
                pref = (device.range_min + device.range_max) / 2
            values.append(device.clip_value(pref))
        return np.array(values, dtype=float)

    def _weighted_mean(self, scenario: DynamicScenario, sats: np.ndarray) -> float:
        user_ids = scenario.get_active_users()
        if len(user_ids) == 0:
            return 0.0
        weights = np.array(
            [scenario.user_weights.get(uid, 1.0) for uid in user_ids], dtype=float
        )
        if weights.sum() <= 0:
            weights = np.ones_like(weights)
        return float(np.average(sats, weights=weights))

    def initialize_population(self, scenario: DynamicScenario) -> np.ndarray:
        bounds = scenario.get_device_bounds()
        dim = len(bounds)
        population = np.zeros((self.pop_size, dim))

        seed_solutions: List[np.ndarray] = []
        if self.seed_baselines:
            avg_result = SimpleAverageSolver().solve(scenario)
            pri_result = PrioritySolver().solve(scenario)

            avg_sol = np.array(avg_result["solution"], dtype=float)
            pri_sol = np.array(pri_result["solution"], dtype=float)

            seed_solutions.append(avg_sol)
            seed_solutions.append(pri_sol)
            seed_solutions.append((avg_sol + pri_sol) / 2.0)

            # 围绕均值解做局部扰动，优先探索“均值解附近可改进区域”
            for _ in range(4):
                noise = np.random.normal(0.0, 0.03, size=dim)
                perturbed = avg_sol.copy()
                for j, (low, high) in enumerate(bounds):
                    span = high - low
                    perturbed[j] = np.clip(perturbed[j] + noise[j] * span, low, high)
                seed_solutions.append(perturbed)

            for user_id in scenario.get_active_users():
                seed_solutions.append(
                    self._build_user_preference_solution(scenario, user_id)
                )

        unique_seed = []
        seen = set()
        for sol in seed_solutions:
            key = tuple(np.round(sol, 6))
            if key not in seen:
                seen.add(key)
                unique_seed.append(sol)

        seed_count = min(len(unique_seed), self.pop_size)
        for i in range(seed_count):
            population[i] = unique_seed[i]

        for i in range(seed_count, self.pop_size):
            for j, (low, high) in enumerate(bounds):
                population[i, j] = np.random.uniform(low, high)

        return population

    def evaluate_population(
        self, population: np.ndarray, scenario: DynamicScenario
    ) -> np.ndarray:
        """原每用户目标 + 均值/加权均值/最差/几何均值。"""
        objectives = []
        for ind in population:
            sats = self._evaluate_vector_cached(scenario, ind)
            if len(sats) == 0:
                objectives.append(np.array([0.0, 0.0, 0.0, 0.0]))
                continue

            mean_sat = float(np.mean(sats))
            wmean_sat = self._weighted_mean(scenario, sats)
            min_sat = float(np.min(sats))
            geo_sat = float(np.exp(np.mean(np.log(np.clip(sats, 1e-10, 1.0)))))

            # NSGA-II按最小化处理
            obj = np.concatenate(
                [-sats, np.array([-mean_sat, -wmean_sat, -min_sat, -geo_sat])]
            )
            objectives.append(obj)

        return np.array(objectives)

    def _pick_final_solution(
        self, scenario: DynamicScenario, population: np.ndarray, front: List[int]
    ) -> Dict[str, Any]:
        pareto_front = [population[i] for i in front]
        pareto_sats = [self._evaluate_vector_cached(scenario, ind) for ind in pareto_front]

        best_idx = 0
        best_score = -np.inf
        for i, sats in enumerate(pareto_sats):
            mean_sat = float(np.mean(sats))
            wmean_sat = self._weighted_mean(scenario, sats)
            min_sat = float(np.min(sats))
            geo_sat = float(np.exp(np.mean(np.log(np.clip(sats, 1e-10, 1.0)))))

            # 均值优先：提升“平均满意度”击败简单均值法的概率
            score = 0.7 * mean_sat + 0.1 * wmean_sat + 0.1 * min_sat + 0.1 * geo_sat
            if score > best_score:
                best_score = score
                best_idx = i

        best_solution = pareto_front[best_idx]
        sats_dict = {
            user_id: s
            for user_id, s in zip(scenario.get_active_users(), pareto_sats[best_idx])
        }
        result = self._format_result(best_solution, sats_dict, self.name)
        result["selection_score"] = float(best_score)
        return self._attach_cache_stats(result)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._format_result(np.array([]), {}, self.name)

        self._clear_evaluation_cache()
        population = self.initialize_population(scenario)

        for _ in range(self.max_gen):
            objectives = self.evaluate_population(population, scenario)
            fronts = self.fast_non_dominated_sort(objectives)
            parents = self.tournament_selection(population, objectives, fronts, [])
            offspring = self.create_offspring(parents, scenario)

            combined_pop = np.vstack([population, offspring])
            combined_obj = self.evaluate_population(combined_pop, scenario)
            combined_fronts = self.fast_non_dominated_sort(combined_obj)

            new_population = []
            front_idx = 0
            while (
                front_idx < len(combined_fronts)
                and len(new_population) + len(combined_fronts[front_idx]) <= self.pop_size
            ):
                for idx in combined_fronts[front_idx]:
                    new_population.append(combined_pop[idx])
                front_idx += 1

            if len(new_population) < self.pop_size and front_idx < len(combined_fronts):
                last_front = combined_fronts[front_idx]
                crowding_dists = self.crowding_distance(combined_obj, last_front)
                sorted_indices = np.argsort(crowding_dists)[::-1]
                remaining = self.pop_size - len(new_population)
                for i in range(remaining):
                    new_population.append(combined_pop[last_front[sorted_indices[i]]])

            population = np.array(new_population)

        objectives = self.evaluate_population(population, scenario)
        fronts = self.fast_non_dominated_sort(objectives)
        if fronts and fronts[0]:
            return self._pick_final_solution(scenario, population, fronts[0])

        return self._attach_cache_stats(SimpleAverageSolver().solve(scenario))
