"""NSGA-II v3.2 Hybrid 求解器（v3/v3.1 场景自适应切换）。

原理与计算步骤：
1) 先运行 v3 获取高效率候选解（均值表现通常更稳）。
2) 基于 v3 结果计算风险指标（min / q20 / CVaR）。
3) 若风险超过阈值（如 min 或 CVaR 过低），触发 v3.1 强化搜索。
4) 在 v3 与 v3.1 候选间执行混合择优：
   - 风险场景优先比较尾部质量；
   - 同时限制平均满意度不可显著恶化。
5) 输出最终选择结果及混合决策元信息。

该方法用于在“简单场景保 v3 速度与均值”与“复杂场景保尾部公平”之间做动态折中。
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from core.scenario import DynamicScenario
from solvers.base_solver import BaseSolver
from solvers.nsga2_v31_solver import NSGA2V31Solver
from solvers.nsga2_v3_solver import NSGA2V3Solver


class NSGA2V32HybridSolver(BaseSolver):
    """NSGA-II v3.2 Hybrid: 先 v3，风险触发后用 v3.1 兜底。"""

    def __init__(
        self,
        pop_size: int = 20,
        max_gen: int = 50,
        seed_baselines: bool = True,
        early_stop_patience: int = 6,
        early_stop_delta: float = 3e-4,
        adaptive_budget: bool = True,
        cvar_alpha: float = 0.2,
        stage1_min_floor: float = 0.3,
        stage1_cvar_floor: float = 0.4,
        weight_mean: float = 0.28,
        weight_wmean: float = 0.12,
        weight_min: float = 0.19,
        weight_q20: float = 0.18,
        weight_cvar: float = 0.23,
        risk_min_trigger: float = 0.72,
        risk_cvar_trigger: float = 0.78,
        risk_q20_trigger: float = 0.76,
        avg_drop_tolerance: float = 0.015,
    ):
        super().__init__("NSGA-II v3.2 Hybrid")

        self.v3 = NSGA2V3Solver(
            pop_size=pop_size,
            max_gen=max_gen,
            seed_baselines=seed_baselines,
            early_stop_patience=early_stop_patience,
            early_stop_delta=early_stop_delta,
            adaptive_budget=adaptive_budget,
        )
        self.v31 = NSGA2V31Solver(
            pop_size=pop_size,
            max_gen=max_gen,
            seed_baselines=seed_baselines,
            early_stop_patience=early_stop_patience,
            early_stop_delta=early_stop_delta,
            adaptive_budget=adaptive_budget,
            cvar_alpha=cvar_alpha,
            stage1_min_floor=stage1_min_floor,
            stage1_cvar_floor=stage1_cvar_floor,
            weight_mean=weight_mean,
            weight_wmean=weight_wmean,
            weight_min=weight_min,
            weight_q20=weight_q20,
            weight_cvar=weight_cvar,
        )

        self.cvar_alpha = float(np.clip(cvar_alpha, 0.05, 0.5))
        self.risk_min_trigger = float(risk_min_trigger)
        self.risk_cvar_trigger = float(risk_cvar_trigger)
        self.risk_q20_trigger = float(risk_q20_trigger)
        self.avg_drop_tolerance = float(avg_drop_tolerance)

    def _tail_metrics(self, satisfactions: Dict[str, float]) -> Dict[str, float]:
        vals = np.array(list(satisfactions.values()), dtype=float)
        if vals.size == 0:
            return {"avg": 0.0, "min": 0.0, "q20": 0.0, "cvar": 0.0}

        k = max(1, int(np.ceil(self.cvar_alpha * vals.size)))
        tail = np.sort(vals)[:k]
        return {
            "avg": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "q20": float(np.quantile(vals, 0.2)),
            "cvar": float(np.mean(tail)),
        }

    def _hybrid_score(self, m: Dict[str, float]) -> float:
        return 0.35 * m["avg"] + 0.25 * m["min"] + 0.20 * m["q20"] + 0.20 * m["cvar"]

    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        if scenario.get_user_count() == 0:
            return self._format_result(np.array([]), {}, self.name)

        r3 = self.v3.solve(scenario)
        m3 = self._tail_metrics(r3.get("satisfactions", {}))

        risk_triggered = (
            m3["min"] < self.risk_min_trigger
            or m3["cvar"] < self.risk_cvar_trigger
            or m3["q20"] < self.risk_q20_trigger
        )

        if not risk_triggered:
            out = dict(r3)
            out["method"] = self.name
            out["hybrid_meta"] = {
                "selected": "v3",
                "risk_triggered": False,
                "metrics_v3": m3,
                "metrics_v31": None,
            }
            return out

        r31 = self.v31.solve(scenario)
        m31 = self._tail_metrics(r31.get("satisfactions", {}))

        score3 = self._hybrid_score(m3)
        score31 = self._hybrid_score(m31)

        # 风险场景下优先尾部，但限制均值显著下降
        choose_v31 = False
        if m31["min"] >= m3["min"] and m31["cvar"] >= m3["cvar"]:
            if m31["avg"] + self.avg_drop_tolerance >= m3["avg"]:
                choose_v31 = True
        if not choose_v31 and score31 > score3 and m31["avg"] + self.avg_drop_tolerance >= m3["avg"]:
            choose_v31 = True

        chosen = r31 if choose_v31 else r3
        out = dict(chosen)
        out["method"] = self.name
        out["hybrid_meta"] = {
            "selected": "v3.1" if choose_v31 else "v3",
            "risk_triggered": True,
            "metrics_v3": m3,
            "metrics_v31": m31,
            "score_v3": float(score3),
            "score_v31": float(score31),
            "avg_drop_tolerance": float(self.avg_drop_tolerance),
            "risk_thresholds": {
                "min": float(self.risk_min_trigger),
                "q20": float(self.risk_q20_trigger),
                "cvar": float(self.risk_cvar_trigger),
            },
        }
        return out
