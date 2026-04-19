from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.scenario import DynamicScenario
from solvers.pso_nsga2_v3_hybrid_solver import PSONSGA2V3HybridSolver
from solvers.pso_solver import PSOSolver
from utils.config_loader import ConfigLoader


def _quality_score(avg_sat: float, stability: float, worst: float) -> float:
    return 0.5 * avg_sat + 0.25 * stability + 0.25 * worst


def _slow_penalty(mean_time: float, slow_threshold: float) -> float:
    if mean_time <= slow_threshold:
        return 0.0
    ratio = mean_time / slow_threshold
    return float(min(0.08, 0.04 * (ratio - 1.0)))


@dataclass
class MethodMetrics:
    method: str
    avg_satisfaction: float
    worst_guarantee: float
    stability: float
    mean_solve_time_sec: float
    quality_score: float
    penalty: float
    final_score: float


@dataclass
class HybridComboResult:
    pso_swarm_size: int
    pso_max_iter: int
    elite_count: int
    nsga_max_gen: int
    hybrid_metrics: MethodMetrics
    pso_metrics: MethodMetrics
    gap_vs_pso: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pso_swarm_size": self.pso_swarm_size,
            "pso_max_iter": self.pso_max_iter,
            "elite_count": self.elite_count,
            "nsga_max_gen": self.nsga_max_gen,
            "hybrid_final_score": self.hybrid_metrics.final_score,
            "pso_final_score": self.pso_metrics.final_score,
            "gap_vs_pso": self.gap_vs_pso,
            "hybrid_avg_satisfaction": self.hybrid_metrics.avg_satisfaction,
            "hybrid_worst_guarantee": self.hybrid_metrics.worst_guarantee,
            "hybrid_stability": self.hybrid_metrics.stability,
            "hybrid_mean_solve_time_sec": self.hybrid_metrics.mean_solve_time_sec,
            "hybrid_penalty": self.hybrid_metrics.penalty,
            "pso_avg_satisfaction": self.pso_metrics.avg_satisfaction,
            "pso_worst_guarantee": self.pso_metrics.worst_guarantee,
            "pso_stability": self.pso_metrics.stability,
            "pso_mean_solve_time_sec": self.pso_metrics.mean_solve_time_sec,
            "pso_penalty": self.pso_metrics.penalty,
        }


def _load_settings(settings_path: Path) -> Dict[str, Any]:
    with open(settings_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_loader(settings: Dict[str, Any]) -> ConfigLoader:
    run = settings.get("run_control", {})
    mode = str(run.get("dataset_mode", "100")).strip().lower()
    count = int(mode)
    dataset_id = "existing_18" if count <= 18 else "generated_1000"
    return ConfigLoader(
        catalog_path=str(run.get("dataset_catalog_path", "config/datasets/catalog.json")),
        dataset_id=dataset_id,
    )


def _scenario_list(settings: Dict[str, Any], loader: ConfigLoader) -> List[str]:
    run = settings.get("run_control", {})
    mode = str(run.get("dataset_mode", "100")).strip().lower()
    target = int(mode)
    all_names = loader.list_scenarios()
    if target >= len(all_names):
        return all_names
    seed = int(run.get("global_seed", 2026))
    rng = np.random.default_rng(seed)
    sampled = rng.choice(all_names, size=target, replace=False).tolist()
    return sorted(sampled)


def _evaluate_solver(
    solver,
    loader: ConfigLoader,
    scenario_names: List[str],
) -> Tuple[float, float, float, float]:
    avg_list: List[float] = []
    min_list: List[float] = []
    times: List[float] = []

    for name in scenario_names:
        config = loader.load_scenario(name)
        scenario = DynamicScenario.from_config(config)

        started = time.perf_counter()
        result = solver.solve(scenario)
        elapsed = time.perf_counter() - started

        avg_list.append(float(result.get("avg_satisfaction", 0.0)))
        min_list.append(float(result.get("min_satisfaction", 0.0)))
        times.append(float(elapsed))

    avg_sat = float(np.mean(avg_list)) if avg_list else 0.0
    worst = float(np.mean(min_list)) if min_list else 0.0
    stability = float(1.0 - np.std(avg_list, ddof=0)) if avg_list else 0.0
    mean_time = float(np.mean(times)) if times else 0.0
    return avg_sat, worst, stability, mean_time


def _compose_metrics(method: str, avg_sat: float, worst: float, stability: float, mean_time: float, slow_threshold: float) -> MethodMetrics:
    q = _quality_score(avg_sat, stability, worst)
    p = _slow_penalty(mean_time, slow_threshold)
    return MethodMetrics(
        method=method,
        avg_satisfaction=avg_sat,
        worst_guarantee=worst,
        stability=stability,
        mean_solve_time_sec=mean_time,
        quality_score=q,
        penalty=p,
        final_score=q - p,
    )


def run_small_grid(
    settings_path: Path,
    tuning_sample_count: int = 30,
) -> pd.DataFrame:
    settings = _load_settings(settings_path)
    loader = _build_loader(settings)

    full_names = _scenario_list(settings, loader)
    seed = int(settings.get("run_control", {}).get("global_seed", 2026))
    rng = np.random.default_rng(seed)
    if tuning_sample_count < len(full_names):
        names = sorted(rng.choice(full_names, size=tuning_sample_count, replace=False).tolist())
    else:
        names = full_names

    pso_conf = settings.get("pso", {})
    hybrid_conf = settings.get("pso_nsga2_v3_hybrid", {})

    pso_solver = PSOSolver(
        swarm_size=int(pso_conf.get("swarm_size", 24)),
        max_iter=int(pso_conf.get("max_iter", 45)),
        w=float(pso_conf.get("w", 0.72)),
        c1=float(pso_conf.get("c1", 1.45)),
        c2=float(pso_conf.get("c2", 1.45)),
        random_seed=int(pso_conf.get("random_seed", seed)),
    )

    pso_avg, pso_worst, pso_stab, pso_time = _evaluate_solver(pso_solver, loader, names)

    grid = list(
        itertools.product(
            [int(hybrid_conf.get("pso_swarm_size", 24)), 30],
            [int(hybrid_conf.get("pso_max_iter", 16)), 24],
            [int(hybrid_conf.get("elite_count", 8)), 12],
            [int(hybrid_conf.get("nsga_max_gen", 50)), 70],
        )
    )

    records: List[HybridComboResult] = []
    for i, (swarm_size, pso_iter, elite_count, nsga_gen) in enumerate(grid, start=1):
        print(
            f"[Grid {i:02d}/{len(grid)}] "
            f"swarm={swarm_size}, pso_iter={pso_iter}, elite={elite_count}, nsga_gen={nsga_gen}"
        )

        hybrid_solver = PSONSGA2V3HybridSolver(
            pso_swarm_size=int(swarm_size),
            pso_max_iter=int(pso_iter),
            pso_w=float(hybrid_conf.get("pso_w", 0.72)),
            pso_c1=float(hybrid_conf.get("pso_c1", 1.45)),
            pso_c2=float(hybrid_conf.get("pso_c2", 1.45)),
            elite_count=int(elite_count),
            inject_ratio_min=float(hybrid_conf.get("inject_ratio_min", 0.20)),
            inject_ratio_max=float(hybrid_conf.get("inject_ratio_max", 0.35)),
            elite_neighbor_count=int(hybrid_conf.get("elite_neighbor_count", 2)),
            neighbor_noise_scale=float(hybrid_conf.get("neighbor_noise_scale", 0.025)),
            diversity_min_dist=float(hybrid_conf.get("diversity_min_dist", 0.075)),
            nsga_gen_bonus_max_ratio=float(hybrid_conf.get("nsga_gen_bonus_max_ratio", 0.35)),
            nsga_pop_size=int(hybrid_conf.get("nsga_pop_size", 20)),
            nsga_max_gen=int(nsga_gen),
            seed_baselines=bool(hybrid_conf.get("seed_baselines", True)),
            early_stop_patience=int(hybrid_conf.get("early_stop_patience", 6)),
            early_stop_delta=float(hybrid_conf.get("early_stop_delta", 3e-4)),
            adaptive_budget=bool(hybrid_conf.get("adaptive_budget", True)),
            random_seed=int(hybrid_conf.get("random_seed", seed)),
        )

        h_avg, h_worst, h_stab, h_time = _evaluate_solver(hybrid_solver, loader, names)

        baseline_time = float(np.median([pso_time, h_time]))
        slow_threshold = max(0.001, 2.0 * baseline_time)

        pso_metrics = _compose_metrics("粒子群优化", pso_avg, pso_worst, pso_stab, pso_time, slow_threshold)
        hybrid_metrics = _compose_metrics("PSO+NSGA-II v3 Hybrid", h_avg, h_worst, h_stab, h_time, slow_threshold)

        records.append(
            HybridComboResult(
                pso_swarm_size=int(swarm_size),
                pso_max_iter=int(pso_iter),
                elite_count=int(elite_count),
                nsga_max_gen=int(nsga_gen),
                hybrid_metrics=hybrid_metrics,
                pso_metrics=pso_metrics,
                gap_vs_pso=float(hybrid_metrics.final_score - pso_metrics.final_score),
            )
        )

    df = pd.DataFrame([r.to_dict() for r in records]).sort_values("gap_vs_pso", ascending=False)
    return df


def validate_on_full_100(settings_path: Path, best_row: Dict[str, Any]) -> Dict[str, Any]:
    settings = _load_settings(settings_path)
    loader = _build_loader(settings)
    names = _scenario_list(settings, loader)

    seed = int(settings.get("run_control", {}).get("global_seed", 2026))
    pso_conf = settings.get("pso", {})
    hybrid_conf = settings.get("pso_nsga2_v3_hybrid", {})

    pso_solver = PSOSolver(
        swarm_size=int(pso_conf.get("swarm_size", 24)),
        max_iter=int(pso_conf.get("max_iter", 45)),
        w=float(pso_conf.get("w", 0.72)),
        c1=float(pso_conf.get("c1", 1.45)),
        c2=float(pso_conf.get("c2", 1.45)),
        random_seed=int(pso_conf.get("random_seed", seed)),
    )
    hybrid_solver = PSONSGA2V3HybridSolver(
        pso_swarm_size=int(best_row["pso_swarm_size"]),
        pso_max_iter=int(best_row["pso_max_iter"]),
        pso_w=float(hybrid_conf.get("pso_w", 0.72)),
        pso_c1=float(hybrid_conf.get("pso_c1", 1.45)),
        pso_c2=float(hybrid_conf.get("pso_c2", 1.45)),
        elite_count=int(best_row["elite_count"]),
        inject_ratio_min=float(hybrid_conf.get("inject_ratio_min", 0.20)),
        inject_ratio_max=float(hybrid_conf.get("inject_ratio_max", 0.35)),
        elite_neighbor_count=int(hybrid_conf.get("elite_neighbor_count", 2)),
        neighbor_noise_scale=float(hybrid_conf.get("neighbor_noise_scale", 0.025)),
        diversity_min_dist=float(hybrid_conf.get("diversity_min_dist", 0.075)),
        nsga_gen_bonus_max_ratio=float(hybrid_conf.get("nsga_gen_bonus_max_ratio", 0.35)),
        nsga_pop_size=int(hybrid_conf.get("nsga_pop_size", 20)),
        nsga_max_gen=int(best_row["nsga_max_gen"]),
        seed_baselines=bool(hybrid_conf.get("seed_baselines", True)),
        early_stop_patience=int(hybrid_conf.get("early_stop_patience", 6)),
        early_stop_delta=float(hybrid_conf.get("early_stop_delta", 3e-4)),
        adaptive_budget=bool(hybrid_conf.get("adaptive_budget", True)),
        random_seed=int(hybrid_conf.get("random_seed", seed)),
    )

    pso_avg, pso_worst, pso_stab, pso_time = _evaluate_solver(pso_solver, loader, names)
    h_avg, h_worst, h_stab, h_time = _evaluate_solver(hybrid_solver, loader, names)

    baseline_time = float(np.median([pso_time, h_time]))
    slow_threshold = max(0.001, 2.0 * baseline_time)

    pso_metrics = _compose_metrics("粒子群优化", pso_avg, pso_worst, pso_stab, pso_time, slow_threshold)
    hybrid_metrics = _compose_metrics("PSO+NSGA-II v3 Hybrid", h_avg, h_worst, h_stab, h_time, slow_threshold)

    return {
        "scenario_count": len(names),
        "pso": pso_metrics.__dict__,
        "hybrid": hybrid_metrics.__dict__,
        "gap_vs_pso": float(hybrid_metrics.final_score - pso_metrics.final_score),
    }


def update_solver_settings(settings_path: Path, best_row: Dict[str, Any]) -> None:
    settings = _load_settings(settings_path)
    conf = settings.setdefault("pso_nsga2_v3_hybrid", {})
    conf["pso_swarm_size"] = int(best_row["pso_swarm_size"])
    conf["pso_max_iter"] = int(best_row["pso_max_iter"])
    conf["elite_count"] = int(best_row["elite_count"])
    conf["nsga_max_gen"] = int(best_row["nsga_max_gen"])

    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


def main() -> None:
    settings_path = PROJECT_ROOT / "config" / "solver_settings.json"
    out_dir = PROJECT_ROOT / "outputs" / "hyperparam_tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("开始小网格调参（样本场景数=30）...")
    df = run_small_grid(settings_path=settings_path, tuning_sample_count=30)
    csv_path = out_dir / "pso_nsga2_v3_hybrid_small_grid.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    best = df.iloc[0].to_dict()
    print("\n小网格最优组合:")
    print(
        f"- swarm={int(best['pso_swarm_size'])}, pso_iter={int(best['pso_max_iter'])}, "
        f"elite={int(best['elite_count'])}, nsga_gen={int(best['nsga_max_gen'])}"
    )
    print(
        f"- gap_vs_pso={best['gap_vs_pso']:.4f}, "
        f"hybrid_final={best['hybrid_final_score']:.4f}, pso_final={best['pso_final_score']:.4f}"
    )

    print("\n在完整 100 场景上验证最优组合...")
    full = validate_on_full_100(settings_path=settings_path, best_row=best)
    full_path = out_dir / "pso_nsga2_v3_hybrid_best_full100.json"
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(full, f, ensure_ascii=False, indent=2)

    print("\n完整 100 场景验证结果:")
    print(f"- 场景数: {full['scenario_count']}")
    print(
        f"- Hybrid final={full['hybrid']['final_score']:.4f}, "
        f"PSO final={full['pso']['final_score']:.4f}, "
        f"gap={full['gap_vs_pso']:.4f}"
    )

    update_solver_settings(settings_path=settings_path, best_row=best)
    print(f"\n已回写最优参数到: {settings_path}")
    print(f"调参明细: {csv_path}")
    print(f"100 场景验证: {full_path}")


if __name__ == "__main__":
    main()
