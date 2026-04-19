from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SETTINGS_PATH = PROJECT_ROOT / "config" / "solver_settings.json"

from core.scenario import DynamicScenario
from solvers.pso_nsga2_v3_hybrid_solver import PSONSGA2V3HybridSolver
from solvers.pso_solver import PSOSolver
from utils.config_loader import ConfigLoader


def quality_score(avg_sat: float, stability: float, worst: float) -> float:
    return 0.5 * avg_sat + 0.25 * stability + 0.25 * worst


def slow_penalty(mean_time: float, slow_threshold: float) -> float:
    if mean_time <= slow_threshold:
        return 0.0
    ratio = mean_time / slow_threshold
    return float(min(0.08, 0.04 * (ratio - 1.0)))


def evaluate_solver(solver, loader: ConfigLoader, names: List[str]) -> Tuple[float, float, float, float]:
    avg_list: List[float] = []
    min_list: List[float] = []
    time_list: List[float] = []

    for scenario_name in names:
        config = loader.load_scenario(scenario_name)
        scenario = DynamicScenario.from_config(config)

        t0 = time.perf_counter()
        result = solver.solve(scenario)
        elapsed = time.perf_counter() - t0

        avg_list.append(float(result.get("avg_satisfaction", 0.0)))
        min_list.append(float(result.get("min_satisfaction", 0.0)))
        time_list.append(float(elapsed))

    avg_sat = float(np.mean(avg_list)) if avg_list else 0.0
    worst = float(np.mean(min_list)) if min_list else 0.0
    stability = float(1.0 - np.std(avg_list, ddof=0)) if avg_list else 0.0
    mean_time = float(np.mean(time_list)) if time_list else 0.0
    return avg_sat, worst, stability, mean_time


def final_score(metrics: Tuple[float, float, float, float], slow_threshold: float) -> Dict[str, float]:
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


def load_settings() -> Dict:
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_settings(settings: Dict) -> None:
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


def main() -> None:
    settings = load_settings()
    run = settings.get("run_control", {})
    seed = int(run.get("global_seed", 2026))

    loader = ConfigLoader(
        catalog_path=str(run.get("dataset_catalog_path", "config/datasets/catalog.json")),
        dataset_id="generated_1000",
    )

    all_names = loader.list_scenarios()
    rng = np.random.default_rng(seed)
    sample_count = 50
    if sample_count < len(all_names):
        names = sorted(rng.choice(all_names, size=sample_count, replace=False).tolist())
    else:
        names = all_names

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

    print(f"[baseline] evaluating PSO on {len(names)} scenarios...")
    pso_metrics_raw = evaluate_solver(pso_solver, loader, names)

    inject_ratio_min_values = [0.18, 0.20, 0.22]
    inject_ratio_max_values = [0.33, 0.35, 0.37]
    noise_values = [0.03, 0.035]
    bonus_values = [0.25, 0.30]

    grid = [
        combo
        for combo in itertools.product(
            inject_ratio_min_values,
            inject_ratio_max_values,
            noise_values,
            bonus_values,
        )
        if combo[1] > combo[0]
    ]

    records: List[Dict] = []
    total = len(grid)
    started_all = time.perf_counter()

    for idx, (inject_min, inject_max, noise, bonus) in enumerate(grid, start=1):
        t0 = time.perf_counter()
        hybrid_solver = PSONSGA2V3HybridSolver(
            pso_swarm_size=int(hybrid_conf.get("pso_swarm_size", 30)),
            pso_max_iter=int(hybrid_conf.get("pso_max_iter", 24)),
            pso_w=float(hybrid_conf.get("pso_w", 0.72)),
            pso_c1=float(hybrid_conf.get("pso_c1", 1.45)),
            pso_c2=float(hybrid_conf.get("pso_c2", 1.45)),
            elite_count=int(hybrid_conf.get("elite_count", 8)),
            inject_ratio_min=float(inject_min),
            inject_ratio_max=float(inject_max),
            elite_neighbor_count=int(hybrid_conf.get("elite_neighbor_count", 2)),
            neighbor_noise_scale=float(noise),
            diversity_min_dist=float(hybrid_conf.get("diversity_min_dist", 0.075)),
            nsga_gen_bonus_max_ratio=float(bonus),
            nsga_pop_size=int(hybrid_conf.get("nsga_pop_size", 20)),
            nsga_max_gen=int(hybrid_conf.get("nsga_max_gen", 70)),
            seed_baselines=bool(hybrid_conf.get("seed_baselines", True)),
            early_stop_patience=int(hybrid_conf.get("early_stop_patience", 6)),
            early_stop_delta=float(hybrid_conf.get("early_stop_delta", 3e-4)),
            adaptive_budget=bool(hybrid_conf.get("adaptive_budget", True)),
            random_seed=int(hybrid_conf.get("random_seed", seed)),
        )

        hybrid_metrics_raw = evaluate_solver(hybrid_solver, loader, names)
        baseline_time = float(np.median([pso_metrics_raw[3], hybrid_metrics_raw[3]]))
        slow_threshold = max(0.001, 2.0 * baseline_time)

        pso_metrics = final_score(pso_metrics_raw, slow_threshold)
        hybrid_metrics = final_score(hybrid_metrics_raw, slow_threshold)
        gap = float(hybrid_metrics["final_score"] - pso_metrics["final_score"])

        elapsed = time.perf_counter() - t0
        print(
            f"[grid {idx:02d}/{total}] min={inject_min:.2f}, max={inject_max:.2f}, "
            f"noise={noise:.3f}, bonus={bonus:.2f} -> gap={gap:+.6f}, "
            f"hybrid={hybrid_metrics['final_score']:.6f}, pso={pso_metrics['final_score']:.6f}, "
            f"cost={elapsed:.1f}s"
        )

        records.append(
            {
                "inject_ratio_min": inject_min,
                "inject_ratio_max": inject_max,
                "neighbor_noise_scale": noise,
                "nsga_gen_bonus_max_ratio": bonus,
                "gap_vs_pso": gap,
                "hybrid": hybrid_metrics,
                "pso": pso_metrics,
            }
        )

    records.sort(key=lambda x: x["gap_vs_pso"], reverse=True)
    best = records[0]

    hybrid_conf["inject_ratio_min"] = float(best["inject_ratio_min"])
    hybrid_conf["inject_ratio_max"] = float(best["inject_ratio_max"])
    hybrid_conf["neighbor_noise_scale"] = float(best["neighbor_noise_scale"])
    hybrid_conf["nsga_gen_bonus_max_ratio"] = float(best["nsga_gen_bonus_max_ratio"])
    settings["pso_nsga2_v3_hybrid"] = hybrid_conf
    save_settings(settings)

    out_dir = PROJECT_ROOT / "outputs" / "hyperparam_tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hybrid_narrow_50_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "scenario_count": len(names),
                "seed": seed,
                "search_space": {
                    "inject_ratio_min_values": inject_ratio_min_values,
                    "inject_ratio_max_values": inject_ratio_max_values,
                    "neighbor_noise_scale_values": noise_values,
                    "nsga_gen_bonus_max_ratio_values": bonus_values,
                },
                "best": best,
                "top5": records[:5],
                "elapsed_sec": time.perf_counter() - started_all,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n[done] best parameters written to config/solver_settings.json")
    print(
        "[best] "
        f"inject_ratio_min={best['inject_ratio_min']:.2f}, "
        f"inject_ratio_max={best['inject_ratio_max']:.2f}, "
        f"neighbor_noise_scale={best['neighbor_noise_scale']:.3f}, "
        f"nsga_gen_bonus_max_ratio={best['nsga_gen_bonus_max_ratio']:.2f}"
    )
    print(
        "[best-score] "
        f"gap_vs_pso={best['gap_vs_pso']:+.6f}, "
        f"hybrid_final={best['hybrid']['final_score']:.6f}, "
        f"pso_final={best['pso']['final_score']:.6f}"
    )
    print(f"[artifact] {out_path}")


if __name__ == "__main__":
    main()
