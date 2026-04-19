from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.scenario import DynamicScenario
from solvers.pso_nsga2_v3_hybrid_solver import PSONSGA2V3HybridSolver
from solvers.pso_solver import PSOSolver
from utils.config_loader import ConfigLoader


SETTINGS_PATH = PROJECT_ROOT / "config" / "solver_settings.json"
OUT_PATH = PROJECT_ROOT / "outputs" / "hyperparam_tuning" / "hybrid_narrow_50_full100_validation.json"


def quality_score(avg_sat: float, stability: float, worst: float) -> float:
    return 0.5 * avg_sat + 0.25 * stability + 0.25 * worst


def slow_penalty(mean_time: float, slow_threshold: float) -> float:
    if mean_time <= slow_threshold:
        return 0.0
    ratio = mean_time / slow_threshold
    return float(min(0.08, 0.04 * (ratio - 1.0)))


def evaluate_solver_with_progress(
    solver,
    loader: ConfigLoader,
    names: List[str],
    label: str,
) -> Tuple[Tuple[float, float, float, float], List[float]]:
    avg_list: List[float] = []
    min_list: List[float] = []
    time_list: List[float] = []

    total = len(names)
    for i, scenario_name in enumerate(names, start=1):
        config = loader.load_scenario(scenario_name)
        scenario = DynamicScenario.from_config(config)

        t0 = time.perf_counter()
        result = solver.solve(scenario)
        elapsed = time.perf_counter() - t0

        avg_list.append(float(result.get("avg_satisfaction", 0.0)))
        min_list.append(float(result.get("min_satisfaction", 0.0)))
        time_list.append(float(elapsed))

        if i % 10 == 0 or i == total:
            print(
                f"[{label}] progress {i:03d}/{total}, "
                f"current_avg={np.mean(avg_list):.6f}, "
                f"current_time={np.mean(time_list):.4f}s"
            )

    avg_sat = float(np.mean(avg_list)) if avg_list else 0.0
    worst = float(np.mean(min_list)) if min_list else 0.0
    stability = float(1.0 - np.std(avg_list, ddof=0)) if avg_list else 0.0
    mean_time = float(np.mean(time_list)) if time_list else 0.0
    return (avg_sat, worst, stability, mean_time), avg_list


def summarize(metrics: Tuple[float, float, float, float], slow_threshold: float) -> Dict[str, float]:
    avg_sat, worst, stability, mean_time = metrics
    q = quality_score(avg_sat, stability, worst)
    p = slow_penalty(mean_time, slow_threshold)
    return {
        "avg_satisfaction": avg_sat,
        "worst_guarantee": worst,
        "stability": stability,
        "mean_solve_time_sec": mean_time,
        "quality_score": q,
        "penalty": p,
        "final_score": q - p,
    }


def main() -> None:
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        settings = json.load(f)

    run = settings.get("run_control", {})
    seed = int(run.get("global_seed", 2026))
    rng = np.random.default_rng(seed)

    loader = ConfigLoader(
        catalog_path=str(run.get("dataset_catalog_path", "config/datasets/catalog.json")),
        dataset_id="generated_1000",
    )

    all_names = loader.list_scenarios()
    scenario_count = 100
    if scenario_count < len(all_names):
        names = sorted(rng.choice(all_names, size=scenario_count, replace=False).tolist())
    else:
        names = all_names

    pso_conf = settings.get("pso", {})
    hybrid_conf = settings.get("pso_nsga2_v3_hybrid", {})

    print(f"[setup] evaluating on {len(names)} scenarios, seed={seed}")

    pso = PSOSolver(
        swarm_size=int(pso_conf.get("swarm_size", 24)),
        max_iter=int(pso_conf.get("max_iter", 45)),
        w=float(pso_conf.get("w", 0.72)),
        c1=float(pso_conf.get("c1", 1.45)),
        c2=float(pso_conf.get("c2", 1.45)),
        random_seed=int(pso_conf.get("random_seed", seed)),
    )

    hybrid = PSONSGA2V3HybridSolver(
        pso_swarm_size=int(hybrid_conf.get("pso_swarm_size", 30)),
        pso_max_iter=int(hybrid_conf.get("pso_max_iter", 24)),
        pso_w=float(hybrid_conf.get("pso_w", 0.72)),
        pso_c1=float(hybrid_conf.get("pso_c1", 1.45)),
        pso_c2=float(hybrid_conf.get("pso_c2", 1.45)),
        elite_count=int(hybrid_conf.get("elite_count", 8)),
        inject_ratio_min=float(hybrid_conf.get("inject_ratio_min", 0.22)),
        inject_ratio_max=float(hybrid_conf.get("inject_ratio_max", 0.37)),
        elite_neighbor_count=int(hybrid_conf.get("elite_neighbor_count", 2)),
        neighbor_noise_scale=float(hybrid_conf.get("neighbor_noise_scale", 0.035)),
        diversity_min_dist=float(hybrid_conf.get("diversity_min_dist", 0.075)),
        nsga_gen_bonus_max_ratio=float(hybrid_conf.get("nsga_gen_bonus_max_ratio", 0.25)),
        nsga_pop_size=int(hybrid_conf.get("nsga_pop_size", 20)),
        nsga_max_gen=int(hybrid_conf.get("nsga_max_gen", 70)),
        seed_baselines=bool(hybrid_conf.get("seed_baselines", True)),
        early_stop_patience=int(hybrid_conf.get("early_stop_patience", 6)),
        early_stop_delta=float(hybrid_conf.get("early_stop_delta", 3e-4)),
        adaptive_budget=bool(hybrid_conf.get("adaptive_budget", True)),
        random_seed=int(hybrid_conf.get("random_seed", seed)),
    )

    pso_metrics_raw, pso_per_scenario_avg = evaluate_solver_with_progress(pso, loader, names, "PSO")
    hybrid_metrics_raw, hybrid_per_scenario_avg = evaluate_solver_with_progress(hybrid, loader, names, "Hybrid")

    baseline_time = float(np.median([pso_metrics_raw[3], hybrid_metrics_raw[3]]))
    slow_threshold = max(0.001, 2.0 * baseline_time)

    pso_metrics = summarize(pso_metrics_raw, slow_threshold)
    hybrid_metrics = summarize(hybrid_metrics_raw, slow_threshold)
    gap = float(hybrid_metrics["final_score"] - pso_metrics["final_score"])

    pso_arr = np.array(pso_per_scenario_avg, dtype=float)
    hybrid_arr = np.array(hybrid_per_scenario_avg, dtype=float)
    win = int(np.sum(hybrid_arr > pso_arr + 1e-9))
    loss = int(np.sum(hybrid_arr + 1e-9 < pso_arr))
    tie = int(len(names) - win - loss)

    payload = {
        "scenario_count": len(names),
        "seed": seed,
        "hybrid_params_used": {
            "inject_ratio_min": float(hybrid_conf.get("inject_ratio_min", 0.22)),
            "inject_ratio_max": float(hybrid_conf.get("inject_ratio_max", 0.37)),
            "neighbor_noise_scale": float(hybrid_conf.get("neighbor_noise_scale", 0.035)),
            "nsga_gen_bonus_max_ratio": float(hybrid_conf.get("nsga_gen_bonus_max_ratio", 0.25)),
        },
        "pso": pso_metrics,
        "hybrid": hybrid_metrics,
        "gap_vs_pso": gap,
        "scenario_win_loss_tie_by_avg_sat": {
            "win": win,
            "loss": loss,
            "tie": tie,
            "win_rate": float(win / len(names)) if names else 0.0,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n[done] full100 validation finished")
    print(
        f"[score] hybrid={hybrid_metrics['final_score']:.6f}, "
        f"pso={pso_metrics['final_score']:.6f}, gap={gap:+.6f}"
    )
    print(
        f"[winrate] win={win}, loss={loss}, tie={tie}, "
        f"win_rate={payload['scenario_win_loss_tie_by_avg_sat']['win_rate']:.2%}"
    )
    print(f"[artifact] {OUT_PATH}")


if __name__ == "__main__":
    main()
