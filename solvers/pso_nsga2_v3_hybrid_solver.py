"""PSO + NSGA-II v3 混合求解器。

原理与计算步骤：
1) 先用 PSO 快速搜索，获得若干高质量候选（Top-K）。
2) 将 PSO 候选注入 NSGA-II v3 初始种群，作为热启动种子。
3) 运行 v3 的非支配进化与早停机制进行精修。
4) 在第一前沿按 v3 联合评分择优输出。

该混合方法希望结合：
- PSO 的快速收敛与局部强化能力；
- NSGA-II v3 在多目标平衡与稳定性方面的优势。
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from core.scenario import DynamicScenario
from solvers.base_solver import BaseSolver
from solvers.nsga2_v3_solver import NSGA2V3Solver


class PSONSGA2V3HybridSolver(BaseSolver):
    """PSO + NSGA-II v3 混合求解器。"""

    def __init__(
        self,
        pso_swarm_size: int = 24,
        pso_max_iter: int = 16,
        pso_w: float = 0.72,
        pso_c1: float = 1.45,
        pso_c2: float = 1.45,
        elite_count: int = 8,
        nsga_pop_size: int = 24,
        nsga_max_gen: int = 50,
        seed_baselines: bool = True,
        early_stop_patience: int = 6,
        early_stop_delta: float = 3e-4,
        adaptive_budget: bool = True,
        random_seed: int = 2026,
        inject_ratio_min: float = 0.20,
        inject_ratio_max: float = 0.35,
        elite_neighbor_count: int = 2,
        neighbor_noise_scale: float = 0.025,
        diversity_min_dist: float = 0.075,
        nsga_gen_bonus_max_ratio: float = 0.35,
    ):
        super().__init__("PSO+NSGA-II v3 Hybrid")

        self.pso_swarm_size = int(pso_swarm_size)
        self.pso_max_iter = int(pso_max_iter)
        self.pso_w = float(pso_w)
        self.pso_c1 = float(pso_c1)
        self.pso_c2 = float(pso_c2)
        self.elite_count = int(max(2, elite_count))
        self.random_seed = int(random_seed)
        self.inject_ratio_min = float(np.clip(inject_ratio_min, 0.05, 0.6))
        self.inject_ratio_max = float(np.clip(inject_ratio_max, self.inject_ratio_min, 0.8))
        self.elite_neighbor_count = int(max(0, elite_neighbor_count))
        self.neighbor_noise_scale = float(max(1e-4, neighbor_noise_scale))
        self.diversity_min_dist = float(max(0.0, diversity_min_dist))
        self.nsga_gen_bonus_max_ratio = float(np.clip(nsga_gen_bonus_max_ratio, 0.0, 1.0))

        self.nsga = NSGA2V3Solver(
            pop_size=int(nsga_pop_size),
            max_gen=int(nsga_max_gen),
            seed_baselines=bool(seed_baselines),
            early_stop_patience=int(early_stop_patience),
            early_stop_delta=float(early_stop_delta),
            adaptive_budget=bool(adaptive_budget),
        )

    def _selection_score(self, scenario: DynamicScenario, sats: np.ndarray) -> float:
        mean_sat = float(np.mean(sats))
        wmean_sat = self.nsga._weighted_mean(scenario, sats)
        min_sat = float(np.min(sats))
        geo_sat = float(np.exp(np.mean(np.log(np.clip(sats, 1e-10, 1.0)))))
        return 0.7 * mean_sat + 0.1 * wmean_sat + 0.1 * min_sat + 0.1 * geo_sat

    def _bounds_arrays(self, scenario: DynamicScenario) -> Tuple[np.ndarray, np.ndarray]:
        bounds = scenario.get_device_bounds()
        lows = np.array([b[0] for b in bounds], dtype=float)
        highs = np.array([b[1] for b in bounds], dtype=float)
        return lows, highs

    def _score_vector(
        self,
        scenario: DynamicScenario,
        vec: np.ndarray,
        lows: np.ndarray,
        highs: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        clipped = np.clip(np.asarray(vec, dtype=float), lows, highs)
        sats = self.nsga._evaluate_vector_cached(scenario, clipped)
        score = self._selection_score(scenario, sats)
        return score, sats

    def _run_pso_phase(
        self,
        scenario: DynamicScenario,
        lows: np.ndarray,
        highs: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, float, Dict[str, float]]:
        dim = len(lows)
        x = np.array([rng.uniform(lows, highs) for _ in range(self.pso_swarm_size)])
        span = highs - lows
        v = rng.uniform(-0.1 * span, 0.1 * span, size=(self.pso_swarm_size, dim))

        pbest = x.copy()
        pbest_scores = np.array([self._score_vector(scenario, xi, lows, highs)[0] for xi in x])
        g_idx = int(np.argmax(pbest_scores))
        gbest = pbest[g_idx].copy()
        gbest_score = float(pbest_scores[g_idx])

        for _ in range(self.pso_max_iter):
            r1 = rng.random((self.pso_swarm_size, dim))
            r2 = rng.random((self.pso_swarm_size, dim))
            v = self.pso_w * v + self.pso_c1 * r1 * (pbest - x) + self.pso_c2 * r2 * (gbest - x)
            x = np.clip(x + v, lows, highs)

            for i in range(self.pso_swarm_size):
                score, _ = self._score_vector(scenario, x[i], lows, highs)
                if score > pbest_scores[i]:
                    pbest_scores[i] = score
                    pbest[i] = x[i].copy()
                if score > gbest_score:
                    gbest_score = score
                    gbest = x[i].copy()

        order = np.argsort(pbest_scores)[::-1]
        topk = pbest_scores[order[: max(3, min(len(order), self.elite_count * 2))]]
        score_std = float(np.std(topk, ddof=0)) if len(topk) > 0 else 0.0
        score_gap = float(topk[0] - topk[-1]) if len(topk) > 1 else 0.0

        seeds = []
        norm_span = np.clip(span, 1e-8, None)

        def _is_diverse(candidate: np.ndarray) -> bool:
            if not seeds:
                return True
            for existing in seeds:
                dist = float(np.linalg.norm((candidate - existing) / norm_span) / np.sqrt(dim))
                if dist < self.diversity_min_dist:
                    return False
            return True

        for idx in order:
            candidate = pbest[int(idx)]
            if not _is_diverse(candidate):
                continue
            seeds.append(candidate.copy())
            if len(seeds) >= self.elite_count:
                break

        if not seeds:
            seeds = [gbest.copy()]

        expanded = []
        for seed in seeds:
            expanded.append(seed.copy())
            for _ in range(self.elite_neighbor_count):
                noise = rng.normal(0.0, self.neighbor_noise_scale, size=dim) * span
                neighbor = np.clip(seed + noise, lows, highs)
                expanded.append(neighbor)

        final_seeds = []
        for candidate in expanded:
            if len(final_seeds) == 0:
                final_seeds.append(candidate.copy())
                continue
            is_far = True
            for existing in final_seeds:
                dist = float(np.linalg.norm((candidate - existing) / norm_span) / np.sqrt(dim))
                if dist < max(0.03, self.diversity_min_dist * 0.6):
                    is_far = False
                    break
            if is_far:
                final_seeds.append(candidate.copy())

        if not final_seeds:
            final_seeds = [gbest.copy()]

        phase_meta = {
            "score_std": score_std,
            "score_gap": score_gap,
            "seed_count_before_expand": float(len(seeds)),
            "seed_count_after_expand": float(len(final_seeds)),
        }
        return np.array(final_seeds), float(gbest_score), phase_meta

    def _dynamic_hybrid_policy(self, pso_phase_meta: Dict[str, float]) -> Tuple[float, int]:
        score_std = float(pso_phase_meta.get("score_std", 0.0))
        score_gap = float(pso_phase_meta.get("score_gap", 0.0))

        # 平台期：PSO 精英分差很小，降低注入比并提高 NSGA 预算，让后段有更多进化空间。
        if score_std < 0.0035 and score_gap < 0.010:
            inject_ratio = self.inject_ratio_min
            bonus_ratio = self.nsga_gen_bonus_max_ratio
        elif score_std < 0.0075 and score_gap < 0.020:
            inject_ratio = 0.5 * (self.inject_ratio_min + self.inject_ratio_max)
            bonus_ratio = 0.6 * self.nsga_gen_bonus_max_ratio
        else:
            inject_ratio = self.inject_ratio_max
            bonus_ratio = 0.2 * self.nsga_gen_bonus_max_ratio

        bonus_gen = int(round(self.nsga.max_gen * bonus_ratio))
        return float(inject_ratio), int(max(0, bonus_gen))

    def _inject_seeds(
        self,
        population: np.ndarray,
        seeds: np.ndarray,
        lows: np.ndarray,
        highs: np.ndarray,
        inject_ratio: float,
    ) -> int:
        target = int(round(len(population) * inject_ratio))
        target = max(2, min(len(population), target))
        count = min(target, len(seeds))
        for i in range(count):
            population[i] = np.clip(seeds[i], lows, highs)
        return int(count)

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._format_result(np.array([]), {}, self.name)

        self.nsga._clear_evaluation_cache()
        rng = np.random.default_rng(self.random_seed)
        lows, highs = self._bounds_arrays(scenario)

        pso_seeds, pso_best_score, pso_phase_meta = self._run_pso_phase(scenario, lows, highs, rng)
        inject_ratio, bonus_gen = self._dynamic_hybrid_policy(pso_phase_meta)
        effective_max_gen = int(self.nsga.max_gen + bonus_gen)

        population = self.nsga.initialize_population(scenario)
        injected = self._inject_seeds(population, pso_seeds, lows, highs, inject_ratio=inject_ratio)

        best_score = -np.inf
        stagnant = 0
        effective_gen = 0
        early_stopped = False

        for gen in range(effective_max_gen):
            effective_gen = gen + 1
            objectives = self.nsga.evaluate_population(population, scenario)
            fronts = self.nsga.fast_non_dominated_sort(objectives)
            parents = self.nsga.tournament_selection(population, objectives, fronts, [])
            offspring = self.nsga.create_offspring(parents, scenario)

            combined_pop = np.vstack([population, offspring])
            combined_obj = self.nsga.evaluate_population(combined_pop, scenario)
            combined_fronts = self.nsga.fast_non_dominated_sort(combined_obj)

            new_population = []
            front_idx = 0
            while (
                front_idx < len(combined_fronts)
                and len(new_population) + len(combined_fronts[front_idx]) <= self.nsga.pop_size
            ):
                for idx in combined_fronts[front_idx]:
                    new_population.append(combined_pop[idx])
                front_idx += 1

            if len(new_population) < self.nsga.pop_size and front_idx < len(combined_fronts):
                last_front = combined_fronts[front_idx]
                crowding_dists = self.nsga.crowding_distance(combined_obj, last_front)
                sorted_indices = np.argsort(crowding_dists)[::-1]
                remaining = self.nsga.pop_size - len(new_population)
                for i in range(remaining):
                    new_population.append(combined_pop[last_front[sorted_indices[i]]])

            population = np.array(new_population)

            check_obj = self.nsga.evaluate_population(population, scenario)
            check_fronts = self.nsga.fast_non_dominated_sort(check_obj)
            if check_fronts and check_fronts[0]:
                cur_best = self.nsga._front_best_score(scenario, population, check_fronts[0])
                if cur_best > best_score + self.nsga.early_stop_delta:
                    best_score = cur_best
                    stagnant = 0
                else:
                    stagnant += 1

            if stagnant >= self.nsga.early_stop_patience:
                early_stopped = True
                break

        objectives = self.nsga.evaluate_population(population, scenario)
        fronts = self.nsga.fast_non_dominated_sort(objectives)

        if fronts and fronts[0]:
            result = self.nsga._pick_final_solution(scenario, population, fronts[0])
        else:
            center = (lows + highs) / 2.0
            result = self._format_result(center, {}, self.name)

        result["method"] = self.name
        result["hybrid_meta"] = {
            "pso_phase": {
                "swarm_size": int(self.pso_swarm_size),
                "max_iter": int(self.pso_max_iter),
                "elite_count": int(self.elite_count),
                "best_score": float(pso_best_score),
                "score_std": float(pso_phase_meta.get("score_std", 0.0)),
                "score_gap": float(pso_phase_meta.get("score_gap", 0.0)),
                "seed_count_before_expand": int(pso_phase_meta.get("seed_count_before_expand", 0.0)),
                "seed_count_after_expand": int(pso_phase_meta.get("seed_count_after_expand", 0.0)),
                "inject_ratio": float(inject_ratio),
                "injected_seed_count": int(injected),
            },
            "nsga_phase": {
                "pop_size": int(self.nsga.pop_size),
                "max_gen": int(self.nsga.max_gen),
                "effective_max_gen": int(effective_max_gen),
                "executed_generations": int(effective_gen),
                "early_stopped": bool(early_stopped),
                "early_stop_patience": int(self.nsga.early_stop_patience),
                "early_stop_delta": float(self.nsga.early_stop_delta),
            },
        }
        return result
