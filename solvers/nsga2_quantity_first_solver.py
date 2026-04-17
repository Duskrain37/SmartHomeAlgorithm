"""NSGA-II 多目标进化求解器（quantity-first 版本）。

原理与计算步骤：
1) 初始化种群：在设备边界 [l_d, h_d] 内随机采样候选解向量 x。
2) 目标构建：对每个解计算用户满意度向量 s(x)，并转成最小化目标 f(x)=-s(x)。
3) 非支配排序：按 Pareto 支配关系分层（front 0,1,2...）。
4) 拥挤距离：在同层内计算 crowding distance，鼓励解分布多样性。
5) 锦标赛选择：按“更低 rank + 更高 crowding”选父代。
6) 交叉变异：使用 SBX 交叉与多项式变异产生子代。
7) 环境选择：父代+子代合并，再按 rank/crowding 截断到固定种群规模。
8) 终止并择解：从第一前沿中按均值与最差满意度加权选最终部署解。

参考文献：
- Deb, K., et al. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II.
    https://doi.org/10.1109/4235.996017
- Deb, K., & Agrawal, R. B. (1995). Simulated Binary Crossover for continuous search space.
    https://doi.org/10.1016/B978-0-08-042984-1.50031-1
- Deb, K., & Goyal, M. (1996). A combined genetic adaptive search for engineering design.
    https://doi.org/10.1016/S0045-7825(96)01007-1
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from core.scenario import DynamicScenario
from solvers.average_solver import SimpleAverageSolver
from solvers.base_solver import BaseSolver

class NSGA2Solver(BaseSolver):
    """NSGA-II多目标优化求解器"""
    
    def __init__(self, pop_size: int = 50, max_gen: int = 100):
        super().__init__("nsga2-quantityFirst")
        self.pop_size = pop_size
        self.max_gen = max_gen
        self._cache_round_digits = 8
        self._evaluation_cache: Dict[Tuple[float, ...], np.ndarray] = {}
        self._cache_calls = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _clear_evaluation_cache(self):
        self._evaluation_cache.clear()
        self._cache_calls = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _get_cache_stats(self) -> Dict[str, Any]:
        hit_rate = self._cache_hits / self._cache_calls if self._cache_calls else 0.0
        saved = self._cache_calls - self._cache_misses
        saved_ratio = saved / self._cache_calls if self._cache_calls else 0.0
        return {
            "cache_calls": int(self._cache_calls),
            "cache_hits": int(self._cache_hits),
            "cache_misses": int(self._cache_misses),
            "unique_evaluations": int(self._cache_misses),
            "cache_hit_rate": float(hit_rate),
            "estimated_saved_evaluations": int(saved),
            "estimated_saved_ratio": float(saved_ratio),
        }

    def _attach_cache_stats(self, result: Dict[str, Any]) -> Dict[str, Any]:
        result["cache_stats"] = self._get_cache_stats()
        return result

    def _solution_cache_key(self, solution: np.ndarray) -> Tuple[float, ...]:
        return tuple(np.round(np.asarray(solution, dtype=float), self._cache_round_digits))

    def _evaluate_vector_cached(
        self, scenario: DynamicScenario, solution: np.ndarray
    ) -> np.ndarray:
        self._cache_calls += 1
        key = self._solution_cache_key(solution)
        if key in self._evaluation_cache:
            self._cache_hits += 1
            return self._evaluation_cache[key].copy()

        self._cache_misses += 1
        sats = scenario.evaluate_solution_vector(np.asarray(solution, dtype=float))
        self._evaluation_cache[key] = sats.copy()
        return sats.copy()
    
    def initialize_population(self, scenario: DynamicScenario) -> np.ndarray:
        """初始化种群"""
        bounds = scenario.get_device_bounds()
        population = np.zeros((self.pop_size, len(bounds)))
        
        for i in range(self.pop_size):
            for j, (low, high) in enumerate(bounds):
                population[i, j] = np.random.uniform(low, high)
        
        return population
    
    def evaluate_population(self, population: np.ndarray, 
                            scenario: DynamicScenario) -> np.ndarray:
        """评估种群中所有个体"""
        objectives = []
        for ind in population:
            satisfactions = self._evaluate_vector_cached(scenario, ind)
            # 转换为最小化问题：最大化满意度 = 最小化负满意度
            objectives.append(-satisfactions)
        
        return np.array(objectives)
    
    def fast_non_dominated_sort(self, objectives: np.ndarray) -> List[List[int]]:
        """快速非支配排序"""
        n = len(objectives)
        if n == 0:
            return []

        domination_sets: List[List[int]] = [[] for _ in range(n)]
        dominated_counts = np.zeros(n, dtype=int)
        fronts: List[List[int]] = [[]]

        for p in range(n):
            p_obj = objectives[p]
            for q in range(n):
                if p == q:
                    continue
                q_obj = objectives[q]

                p_dominates_q = np.all(p_obj <= q_obj) and np.any(p_obj < q_obj)
                q_dominates_p = np.all(q_obj <= p_obj) and np.any(q_obj < p_obj)

                if p_dominates_q:
                    domination_sets[p].append(q)
                elif q_dominates_p:
                    dominated_counts[p] += 1

            if dominated_counts[p] == 0:
                fronts[0].append(p)

        front_idx = 0
        while front_idx < len(fronts) and fronts[front_idx]:
            next_front: List[int] = []
            for p in fronts[front_idx]:
                for q in domination_sets[p]:
                    dominated_counts[q] -= 1
                    if dominated_counts[q] == 0:
                        next_front.append(q)

            if next_front:
                fronts.append(next_front)
            front_idx += 1

        return fronts
    
    def crowding_distance(self, objectives: np.ndarray, front: List[int]) -> np.ndarray:
        """计算拥挤度距离"""
        if len(front) <= 2:
            return np.ones(len(front)) * float('inf')
        
        n = len(front)
        distances = np.zeros(n)
        m = objectives.shape[1]
        
        for obj_idx in range(m):
            # 按当前目标排序
            sorted_indices = sorted(range(n), key=lambda i: objectives[front[i], obj_idx])
            sorted_front = [front[i] for i in sorted_indices]
            
            # 边界点
            distances[sorted_indices[0]] = float('inf')
            distances[sorted_indices[-1]] = float('inf')
            
            # 中间点
            if objectives[sorted_front[-1], obj_idx] - objectives[sorted_front[0], obj_idx] > 0:
                for i in range(1, n-1):
                    distances[sorted_indices[i]] += (
                        objectives[sorted_front[i+1], obj_idx] - 
                        objectives[sorted_front[i-1], obj_idx]
                    ) / (
                        objectives[sorted_front[-1], obj_idx] - 
                        objectives[sorted_front[0], obj_idx]
                    )
        
        return distances
    
    def tournament_selection(self, population: np.ndarray, objectives: np.ndarray,
                            fronts: List[List[int]], crowding_dists: List[np.ndarray]) -> np.ndarray:
        """锦标赛选择"""
        # 构建排序等级和拥挤度映射
        rank = np.zeros(len(population), dtype=int)
        crowding = np.zeros(len(population))
        
        for i, front in enumerate(fronts):
            for idx in front:
                rank[idx] = i
        
        # 计算每个个体的拥挤度
        for i, front in enumerate(fronts):
            if front:
                dists = self.crowding_distance(objectives, front)
                for j, idx in enumerate(front):
                    crowding[idx] = dists[j]
        
        # 锦标赛选择
        selected = []
        for _ in range(self.pop_size):
            candidates = np.random.choice(len(population), size=2, replace=False)
            
            if rank[candidates[0]] < rank[candidates[1]]:
                winner = candidates[0]
            elif rank[candidates[0]] > rank[candidates[1]]:
                winner = candidates[1]
            else:
                # 同等级，选择拥挤度大的
                winner = candidates[0] if crowding[candidates[0]] > crowding[candidates[1]] else candidates[1]
            
            selected.append(population[winner].copy())
        
        return np.array(selected)
    
    def simulated_binary_crossover(self, parent1: np.ndarray, parent2: np.ndarray,
                                   bounds: np.ndarray, eta_c: float = 20) -> Tuple[np.ndarray, np.ndarray]:
        """模拟二进制交叉"""
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        for i in range(len(parent1)):
            if np.random.random() < 0.9:
                u = np.random.random()
                if u <= 0.5:
                    beta = (2 * u) ** (1 / (eta_c + 1))
                else:
                    beta = (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                
                child1[i] = 0.5 * ((1 + beta) * parent1[i] + (1 - beta) * parent2[i])
                child2[i] = 0.5 * ((1 - beta) * parent1[i] + (1 + beta) * parent2[i])
                
                # 边界约束
                child1[i] = np.clip(child1[i], bounds[i][0], bounds[i][1])
                child2[i] = np.clip(child2[i], bounds[i][0], bounds[i][1])
        
        return child1, child2
    
    def polynomial_mutation(self, individual: np.ndarray, bounds: np.ndarray,
                           eta_m: float = 20, prob: float = 0.1) -> np.ndarray:
        """多项式变异"""
        mutated = individual.copy()
        
        for i in range(len(individual)):
            if np.random.random() < prob:
                u = np.random.random()
                if u < 0.5:
                    delta = (2 * u) ** (1 / (eta_m + 1)) - 1
                else:
                    delta = 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                
                mutated[i] += delta * (bounds[i][1] - bounds[i][0])
                mutated[i] = np.clip(mutated[i], bounds[i][0], bounds[i][1])
        
        return mutated
    
    def create_offspring(self, parents: np.ndarray, 
                        scenario: DynamicScenario) -> np.ndarray:
        """生成子代"""
        bounds = scenario.get_device_bounds()
        offspring = []
        
        for i in range(0, len(parents), 2):
            if i + 1 < len(parents):
                child1, child2 = self.simulated_binary_crossover(parents[i], parents[i+1], bounds)
            else:
                child1, child2 = parents[i].copy(), parents[i].copy()
            
            child1 = self.polynomial_mutation(child1, bounds)
            child2 = self.polynomial_mutation(child2, bounds)
            
            offspring.append(child1)
            offspring.append(child2)
        
        return np.array(offspring[:self.pop_size])
    
    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        """主求解函数"""
        self._clear_evaluation_cache()
        
        # 初始化种群
        population = self.initialize_population(scenario)
        
        # 进化循环
        for gen in range(self.max_gen):
            # 评估
            objectives = self.evaluate_population(population, scenario)
            
            # 非支配排序
            fronts = self.fast_non_dominated_sort(objectives)
            
            # 锦标赛选择
            parents = self.tournament_selection(population, objectives, fronts, [])
            
            # 生成子代
            offspring = self.create_offspring(parents, scenario)
            
            # 合并种群
            combined_pop = np.vstack([population, offspring])
            combined_obj = self.evaluate_population(combined_pop, scenario)
            
            # 环境选择
            combined_fronts = self.fast_non_dominated_sort(combined_obj)
            
            # 选择下一代
            new_population = []
            front_idx = 0
            
            while len(new_population) + len(combined_fronts[front_idx]) <= self.pop_size:
                for idx in combined_fronts[front_idx]:
                    new_population.append(combined_pop[idx])
                front_idx += 1
            
            # 最后一个前沿按拥挤度选择
            if len(new_population) < self.pop_size:
                last_front = combined_fronts[front_idx]
                crowding_dists = self.crowding_distance(combined_obj, last_front)
                sorted_indices = np.argsort(crowding_dists)[::-1]
                
                remaining = self.pop_size - len(new_population)
                for i in range(remaining):
                    new_population.append(combined_pop[last_front[sorted_indices[i]]])
            
            population = np.array(new_population)
        
        # 最终评估
        objectives = self.evaluate_population(population, scenario)
        fronts = self.fast_non_dominated_sort(objectives)
        
        # 从帕累托前沿中选择最优解
        if fronts and fronts[0]:
            pareto_front = [population[i] for i in fronts[0]]
            pareto_satisfactions = [self._evaluate_vector_cached(scenario, ind) for ind in pareto_front]
            
            # 选择平衡解：最大化最小满意度和平均满意度的组合
            best_idx = 0
            best_score = -1
            for i, sats in enumerate(pareto_satisfactions):
                # 加权得分：0.5 * 平均满意度 + 0.5 * 最小满意度
                score = 0.5 * np.mean(sats) + 0.5 * np.min(sats)
                if score > best_score:
                    best_score = score
                    best_idx = i
            
            best_solution = pareto_front[best_idx]
            satisfactions_dict = {user_id: s for user_id, s in 
                                 zip(scenario.get_active_users(), pareto_satisfactions[best_idx])}

            return self._attach_cache_stats(
                self._format_result(best_solution, satisfactions_dict, self.name)
            )
        else:
            # 回退到平均解
            fallback_solver = SimpleAverageSolver()
            return self._attach_cache_stats(fallback_solver.solve(scenario))