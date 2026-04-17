"""NSGA-II v3.1 求解器（质量强化版）。

原理与计算步骤：
1) 在 v3 的效率优化基础上，提高尾部用户权重，避免“均值高但底部用户差”。
2) 引入风险项 CVaR(alpha)：对最差 alpha 比例用户满意度求均值，抑制尾部风险。
3) 将 q20（20 分位）与 CVaR 一并纳入多目标评估，强化对尾部群体的关注。
4) 最终解采用双阶段：
   - 阶段1：先做公平门槛过滤（min 与 CVaR 同时达标）。
   - 阶段2：在达标候选中按尾部强化评分选最优。

参考文献：
- Deb, K., et al. (2002). NSGA-II.
  https://doi.org/10.1109/4235.996017
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of Conditional Value-at-Risk.
  https://doi.org/10.21314/JOR.2000.038
- Artzner, P., et al. (1999). Coherent Measures of Risk.
  https://doi.org/10.1111/1467-9965.00068
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from core.scenario import DynamicScenario
from solvers.nsga2_v3_solver import NSGA2V3Solver


class NSGA2V31Solver(NSGA2V3Solver):
    """NSGA-II v3.1：尾部强化 + CVaR + 双阶段择解。"""

    def __init__(
        self,
        pop_size: int = 24,
        max_gen: int = 60,
        seed_baselines: bool = True,
        early_stop_patience: int = 8,
        early_stop_delta: float = 1e-4,
        adaptive_budget: bool = True,
        cvar_alpha: float = 0.2,
        stage1_min_floor: float = 0.35,
        stage1_cvar_floor: float = 0.45,
        weight_mean: float = 0.25,
        weight_wmean: float = 0.10,
        weight_min: float = 0.20,
        weight_q20: float = 0.20,
        weight_cvar: float = 0.25,
    ):
        super().__init__(
            pop_size=pop_size,
            max_gen=max_gen,
            seed_baselines=seed_baselines,
            early_stop_patience=early_stop_patience,
            early_stop_delta=early_stop_delta,
            adaptive_budget=adaptive_budget,
        )
        self.name = "NSGA-II v3.1"
        self.cvar_alpha = float(np.clip(cvar_alpha, 0.05, 0.5))
        self.stage1_min_floor = float(stage1_min_floor)
        self.stage1_cvar_floor = float(stage1_cvar_floor)

        raw_weights = np.array(
            [weight_mean, weight_wmean, weight_min, weight_q20, weight_cvar], dtype=float
        )
        raw_weights = np.clip(raw_weights, 0.0, None)
        if float(np.sum(raw_weights)) <= 1e-12:
            raw_weights = np.array([0.25, 0.10, 0.20, 0.20, 0.25], dtype=float)
        norm = raw_weights / float(np.sum(raw_weights))
        self.weight_mean = float(norm[0])
        self.weight_wmean = float(norm[1])
        self.weight_min = float(norm[2])
        self.weight_q20 = float(norm[3])
        self.weight_cvar = float(norm[4])

    def _tail_stats(self, sats: np.ndarray) -> Dict[str, float]:
        if sats.size == 0:
            return {
                "mean": 0.0,
                "wmean": 0.0,
                "min": 0.0,
                "geo": 0.0,
                "q20": 0.0,
                "cvar": 0.0,
            }

        mean_sat = float(np.mean(sats))
        min_sat = float(np.min(sats))
        geo_sat = float(np.exp(np.mean(np.log(np.clip(sats, 1e-10, 1.0)))))
        q20_sat = float(np.quantile(sats, 0.2))

        k = max(1, int(np.ceil(self.cvar_alpha * sats.size)))
        tail = np.sort(sats)[:k]
        cvar_sat = float(np.mean(tail))

        return {
            "mean": mean_sat,
            "wmean": 0.0,
            "min": min_sat,
            "geo": geo_sat,
            "q20": q20_sat,
            "cvar": cvar_sat,
        }

    def evaluate_population(self, population: np.ndarray, scenario: DynamicScenario) -> np.ndarray:
        """用户目标 + 尾部强化目标（q20, CVaR）。"""
        objectives = []
        for ind in population:
            sats = self._evaluate_vector_cached(scenario, ind)
            if len(sats) == 0:
                objectives.append(np.array([0.0, 0.0, 0.0, 0.0]))
                continue

            stats = self._tail_stats(sats)
            stats["wmean"] = self._weighted_mean(scenario, sats)

            obj = np.concatenate(
                [
                    -sats,
                    np.array(
                        [
                            -stats["mean"],
                            -stats["wmean"],
                            -stats["min"],
                            -stats["q20"],
                            -stats["cvar"],
                            -stats["geo"],
                        ]
                    ),
                ]
            )
            objectives.append(obj)
        return np.array(objectives)

    def _selection_score(self, scenario: DynamicScenario, sats: np.ndarray) -> float:
        stats = self._tail_stats(sats)
        stats["wmean"] = self._weighted_mean(scenario, sats)
        # 尾部强化评分（权重可调，初始化时自动归一化）
        return float(
            self.weight_mean * stats["mean"]
            + self.weight_wmean * stats["wmean"]
            + self.weight_min * stats["min"]
            + self.weight_q20 * stats["q20"]
            + self.weight_cvar * stats["cvar"]
        )

    def _front_best_score(self, scenario: DynamicScenario, population: np.ndarray, front: List[int]) -> float:
        best = -np.inf
        for idx in front:
            sats = self._evaluate_vector_cached(scenario, population[idx])
            score = self._selection_score(scenario, sats)
            if score > best:
                best = score
        return float(best)

    def _pick_final_solution(self, scenario: DynamicScenario, population: np.ndarray, front: List[int]) -> Dict[str, Any]:
        candidates = [population[i] for i in front]
        sats_list = [self._evaluate_vector_cached(scenario, ind) for ind in candidates]

        mins = np.array([float(np.min(s)) if len(s) else 0.0 for s in sats_list], dtype=float)
        cvars = np.array([self._tail_stats(s)["cvar"] if len(s) else 0.0 for s in sats_list], dtype=float)

        min_gate = max(self.stage1_min_floor, float(np.quantile(mins, 0.6)))
        cvar_gate = max(self.stage1_cvar_floor, float(np.quantile(cvars, 0.55)))

        stage1_idx = [
            i
            for i, sats in enumerate(sats_list)
            if (float(np.min(sats)) >= min_gate and self._tail_stats(sats)["cvar"] >= cvar_gate)
        ]

        if not stage1_idx:
            # 回退：只要求 cvar 不低于中位数
            cvar_med = float(np.median(cvars))
            stage1_idx = [i for i, sats in enumerate(sats_list) if self._tail_stats(sats)["cvar"] >= cvar_med]
        if not stage1_idx:
            stage1_idx = list(range(len(candidates)))

        best_idx = stage1_idx[0]
        best_score = -np.inf
        for i in stage1_idx:
            score = self._selection_score(scenario, sats_list[i])
            if score > best_score:
                best_score = score
                best_idx = i

        best_sol = candidates[best_idx]
        best_sats = sats_list[best_idx]
        sats_dict = {uid: s for uid, s in zip(scenario.get_active_users(), best_sats)}

        result = self._format_result(best_sol, sats_dict, self.name)
        result["selection_score"] = float(best_score)
        result["v31_stage1"] = {
            "min_gate": float(min_gate),
            "cvar_gate": float(cvar_gate),
            "candidate_count": int(len(candidates)),
            "pass_count": int(len(stage1_idx)),
            "cvar_alpha": float(self.cvar_alpha),
            "weights": {
                "mean": float(self.weight_mean),
                "wmean": float(self.weight_wmean),
                "min": float(self.weight_min),
                "q20": float(self.weight_q20),
                "cvar": float(self.weight_cvar),
            },
        }
        return self._attach_cache_stats(result)
