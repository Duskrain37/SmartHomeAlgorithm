"""NSGA-II v3 求解器（效率增强版）。

原理与计算步骤：
1) 自适应预算：根据复杂度 complexity=用户数*设备数动态缩放 pop_size 与 max_gen。
2) 向量化排序：用矩阵比较实现 non-dominated sort，减少 Python 双重循环。
3) 常规进化：执行选择、交叉、变异与环境选择，保持 Pareto 多样性。
4) 早停监控：每代监测第一前沿最好分，若连续 patience 代提升 < delta 则停止。
5) 终局择解：在第一前沿按联合评分挑选最终输出，并记录 v3 元信息。

核心目标是“在不明显损失质量的前提下缩短平均求解时间”。

参考文献：
- Deb, K., et al. (2002). NSGA-II.
    https://doi.org/10.1109/4235.996017
- Jensen, M. T. (2003). Reducing the run-time complexity of multiobjective EAs.
    https://doi.org/10.1109/TEVC.2003.817234
- Prechelt, L. (1998). Early stopping — but when?
    https://link.springer.com/chapter/10.1007/3-540-49430-8_3
"""

from __future__ import annotations

from typing import Dict, Any, List, Tuple

import numpy as np

from core.scenario import DynamicScenario
from solvers.average_solver import SimpleAverageSolver
from solvers.nsga2_v2_solver import NSGA2V2Solver


class NSGA2V3Solver(NSGA2V2Solver):
    """NSGA-II v3: 在 v2 上增加速度优化（早停 + 自适应预算 + 向量化排序）。"""

    def __init__(
        self,
        pop_size: int = 24,
        max_gen: int = 60,
        seed_baselines: bool = True,
        early_stop_patience: int = 8,
        early_stop_delta: float = 1e-4,
        adaptive_budget: bool = True,
    ):
        super().__init__(pop_size=pop_size, max_gen=max_gen, seed_baselines=seed_baselines)
        self.name = "NSGA-II v3"
        self.base_pop_size = int(pop_size)
        self.base_max_gen = int(max_gen)
        self.early_stop_patience = max(2, int(early_stop_patience))
        self.early_stop_delta = float(max(1e-8, early_stop_delta))
        self.adaptive_budget = bool(adaptive_budget)

    def _adaptive_budget(self, scenario: DynamicScenario) -> Tuple[int, int]:
        if not self.adaptive_budget:
            return self.base_pop_size, self.base_max_gen

        users = scenario.get_user_count()
        devices = scenario.get_device_count()
        complexity = users * devices

        pop = self.base_pop_size
        gen = self.base_max_gen

        if complexity <= 12:
            pop = max(12, int(round(self.base_pop_size * 0.70)))
            gen = max(24, int(round(self.base_max_gen * 0.60)))
        elif complexity <= 24:
            pop = max(16, int(round(self.base_pop_size * 0.85)))
            gen = max(36, int(round(self.base_max_gen * 0.80)))
        elif complexity >= 48:
            pop = min(40, int(round(self.base_pop_size * 1.15)))
            gen = min(90, int(round(self.base_max_gen * 1.10)))

        # 保证偶数种群，便于成对交叉
        if pop % 2 == 1:
            pop += 1

        return pop, gen

    def fast_non_dominated_sort(self, objectives: np.ndarray) -> List[List[int]]:
        """向量化非支配排序，减少 Python 双层循环开销。"""
        n = len(objectives)
        if n == 0:
            return []

        less_equal = objectives[:, None, :] <= objectives[None, :, :]
        strictly_less = objectives[:, None, :] < objectives[None, :, :]
        dominates = np.all(less_equal, axis=2) & np.any(strictly_less, axis=2)
        np.fill_diagonal(dominates, False)

        dominated_counts = dominates.sum(axis=0).astype(int)
        domination_sets = [np.where(dominates[i])[0].tolist() for i in range(n)]

        fronts: List[List[int]] = [np.where(dominated_counts == 0)[0].tolist()]
        processed = np.zeros(n, dtype=bool)
        if fronts[0]:
            processed[fronts[0]] = True

        front_idx = 0
        while front_idx < len(fronts) and fronts[front_idx]:
            next_front: List[int] = []
            for p in fronts[front_idx]:
                for q in domination_sets[p]:
                    dominated_counts[q] -= 1
                    if dominated_counts[q] == 0 and not processed[q]:
                        next_front.append(q)
                        processed[q] = True
            if next_front:
                fronts.append(next_front)
            front_idx += 1

        return fronts

    def _front_best_score(self, scenario: DynamicScenario, population: np.ndarray, front: List[int]) -> float:
        best = -np.inf
        for idx in front:
            sats = self._evaluate_vector_cached(scenario, population[idx])
            mean_sat = float(np.mean(sats))
            wmean_sat = self._weighted_mean(scenario, sats)
            min_sat = float(np.min(sats))
            geo_sat = float(np.exp(np.mean(np.log(np.clip(sats, 1e-10, 1.0))))
                            )
            score = 0.7 * mean_sat + 0.1 * wmean_sat + 0.1 * min_sat + 0.1 * geo_sat
            if score > best:
                best = score
        return float(best)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._format_result(np.array([]), {}, self.name)

        original_pop = self.pop_size
        original_gen = self.max_gen
        self.pop_size, self.max_gen = self._adaptive_budget(scenario)

        self._clear_evaluation_cache()
        population = self.initialize_population(scenario)

        best_score = -np.inf
        stagnant = 0
        effective_gen = 0
        early_stopped = False

        for gen in range(self.max_gen):
            effective_gen = gen + 1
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

            check_obj = self.evaluate_population(population, scenario)
            check_fronts = self.fast_non_dominated_sort(check_obj)
            if check_fronts and check_fronts[0]:
                cur_best = self._front_best_score(scenario, population, check_fronts[0])
                if cur_best > best_score + self.early_stop_delta:
                    best_score = cur_best
                    stagnant = 0
                else:
                    stagnant += 1

            if stagnant >= self.early_stop_patience:
                early_stopped = True
                break

        objectives = self.evaluate_population(population, scenario)
        fronts = self.fast_non_dominated_sort(objectives)

        if fronts and fronts[0]:
            result = self._pick_final_solution(scenario, population, fronts[0])
        else:
            result = self._attach_cache_stats(SimpleAverageSolver().solve(scenario))

        result["v3_meta"] = {
            "adaptive_budget": self.adaptive_budget,
            "effective_pop_size": int(self.pop_size),
            "effective_max_gen": int(self.max_gen),
            "executed_generations": int(effective_gen),
            "early_stopped": bool(early_stopped),
            "early_stop_patience": int(self.early_stop_patience),
            "early_stop_delta": float(self.early_stop_delta),
        }

        self.pop_size = original_pop
        self.max_gen = original_gen
        return result
