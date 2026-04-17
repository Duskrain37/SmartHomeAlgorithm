from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.scenario import DynamicScenario
from solvers.nsga2_v3_solver import NSGA2V3Solver
from solvers.nsga2_v31_solver import NSGA2V31Solver
from utils.config_loader import ConfigLoader


def load_reference_scenarios(root: Path) -> List[str]:
    runs_dir = root / "outputs" / "runs"
    run_files = sorted(runs_dir.glob("run_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not run_files:
        raise FileNotFoundError("未找到 runs 日志，无法固定同一批场景。")

    payload = json.loads(run_files[0].read_text(encoding="utf-8"))
    names = payload.get("scenario_names", [])
    if not isinstance(names, list) or not names:
        raise ValueError("最新 runs 日志不包含有效 scenario_names。")
    return sorted([str(x) for x in names])


def build_scenarios(root: Path, scenario_names: List[str]) -> List[DynamicScenario]:
    loader = ConfigLoader(
        catalog_path=str(root / "config" / "datasets" / "catalog.json"),
        dataset_id="generated_1000",
    )
    scenarios: List[DynamicScenario] = []
    for name in scenario_names:
        cfg = loader.load_scenario(name)
        scenarios.append(DynamicScenario.from_config(cfg))
    return scenarios


def metrics_from_results(avg_list: List[float], min_list: List[float], time_list: List[float]) -> Dict[str, float]:
    avg_sat = float(np.mean(avg_list)) if avg_list else 0.0
    worst = float(np.mean(min_list)) if min_list else 0.0
    stability = float(1 - np.std(avg_list, ddof=0)) if avg_list else 0.0
    mean_t = float(np.mean(time_list)) if time_list else 0.0
    final = 0.5 * avg_sat + 0.25 * worst + 0.25 * stability
    return {
        "avg_satisfaction": avg_sat,
        "worst_guarantee": worst,
        "stability": stability,
        "mean_solve_time_sec": mean_t,
        "final_score": float(final),
    }


def eval_solver_on_scenarios(solver, scenarios: List[DynamicScenario]) -> Dict[str, float]:
    avg_list: List[float] = []
    min_list: List[float] = []
    time_list: List[float] = []

    for s in scenarios:
        st = time.perf_counter()
        r = solver.solve(s)
        time_list.append(time.perf_counter() - st)
        avg_list.append(float(r.get("avg_satisfaction", 0.0)))
        min_list.append(float(r.get("min_satisfaction", 0.0)))

    return metrics_from_results(avg_list, min_list, time_list)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    scenario_names = load_reference_scenarios(root)

    rng = np.random.default_rng(2026)
    tune_names = sorted(rng.choice(scenario_names, size=min(30, len(scenario_names)), replace=False).tolist())

    full_scenarios = build_scenarios(root, scenario_names)
    tune_scenarios = build_scenarios(root, tune_names)

    # 与用户沟通后的调优方向：降低尾部强化比重到约55%，并下调双阶段门槛
    weight_presets: List[Tuple[str, Tuple[float, float, float, float, float]]] = [
        ("tail55_a", (0.32, 0.13, 0.17, 0.16, 0.22)),
        ("tail55_b", (0.30, 0.15, 0.18, 0.17, 0.20)),
        ("tail60", (0.28, 0.12, 0.19, 0.18, 0.23)),
    ]

    cvar_alphas = [0.15, 0.2, 0.25]
    min_floors = [0.25, 0.30]
    cvar_floors = [0.35, 0.40]

    combos = list(itertools.product(weight_presets, cvar_alphas, min_floors, cvar_floors))
    print(f"tune scenarios: {len(tune_scenarios)}; full scenarios: {len(full_scenarios)}")
    print(f"grid combos: {len(combos)}")

    rows: List[Dict[str, float]] = []
    for i, ((preset_name, ws), alpha, min_floor, cvar_floor) in enumerate(combos, start=1):
        print(f"[{i:02d}/{len(combos)}] preset={preset_name}, alpha={alpha}, min_floor={min_floor}, cvar_floor={cvar_floor}")
        solver = NSGA2V31Solver(
            pop_size=20,
            max_gen=50,
            seed_baselines=True,
            early_stop_patience=6,
            early_stop_delta=0.0003,
            adaptive_budget=True,
            cvar_alpha=alpha,
            stage1_min_floor=min_floor,
            stage1_cvar_floor=cvar_floor,
            weight_mean=ws[0],
            weight_wmean=ws[1],
            weight_min=ws[2],
            weight_q20=ws[3],
            weight_cvar=ws[4],
        )
        m = eval_solver_on_scenarios(solver, tune_scenarios)
        rows.append(
            {
                "preset": preset_name,
                "cvar_alpha": alpha,
                "stage1_min_floor": min_floor,
                "stage1_cvar_floor": cvar_floor,
                "weight_mean": ws[0],
                "weight_wmean": ws[1],
                "weight_min": ws[2],
                "weight_q20": ws[3],
                "weight_cvar": ws[4],
                **m,
            }
        )

    df_tune = pd.DataFrame(rows).sort_values("final_score", ascending=False).reset_index(drop=True)

    # 在全量100场景上验证前5名
    topk = min(5, len(df_tune))
    validate_rows: List[Dict[str, float]] = []
    for i in range(topk):
        row = df_tune.iloc[i]
        solver = NSGA2V31Solver(
            pop_size=20,
            max_gen=50,
            seed_baselines=True,
            early_stop_patience=6,
            early_stop_delta=0.0003,
            adaptive_budget=True,
            cvar_alpha=float(row["cvar_alpha"]),
            stage1_min_floor=float(row["stage1_min_floor"]),
            stage1_cvar_floor=float(row["stage1_cvar_floor"]),
            weight_mean=float(row["weight_mean"]),
            weight_wmean=float(row["weight_wmean"]),
            weight_min=float(row["weight_min"]),
            weight_q20=float(row["weight_q20"]),
            weight_cvar=float(row["weight_cvar"]),
        )
        m = eval_solver_on_scenarios(solver, full_scenarios)
        validate_rows.append({**row.to_dict(), **{f"full_{k}": v for k, v in m.items()}})

    df_val = pd.DataFrame(validate_rows).sort_values("full_final_score", ascending=False).reset_index(drop=True)
    best = df_val.iloc[0].to_dict()

    # baseline v3 on full scenarios
    v3 = NSGA2V3Solver(
        pop_size=20,
        max_gen=50,
        seed_baselines=True,
        early_stop_patience=6,
        early_stop_delta=0.0003,
        adaptive_budget=True,
    )
    v3_m = eval_solver_on_scenarios(v3, full_scenarios)

    out = root / "outputs" / "hyperparam_tuning"
    out.mkdir(parents=True, exist_ok=True)
    df_tune.to_csv(out / "nsga2_v31_tune_subset30.csv", index=False, encoding="utf-8-sig")
    df_val.to_csv(out / "nsga2_v31_tune_full100_top5.csv", index=False, encoding="utf-8-sig")

    summary = {
        "scenario_count_full": len(full_scenarios),
        "scenario_count_tune": len(tune_scenarios),
        "best_v31": {
            "cvar_alpha": float(best["cvar_alpha"]),
            "stage1_min_floor": float(best["stage1_min_floor"]),
            "stage1_cvar_floor": float(best["stage1_cvar_floor"]),
            "weight_mean": float(best["weight_mean"]),
            "weight_wmean": float(best["weight_wmean"]),
            "weight_min": float(best["weight_min"]),
            "weight_q20": float(best["weight_q20"]),
            "weight_cvar": float(best["weight_cvar"]),
            "metrics_full": {
                "avg_satisfaction": float(best["full_avg_satisfaction"]),
                "worst_guarantee": float(best["full_worst_guarantee"]),
                "stability": float(best["full_stability"]),
                "mean_solve_time_sec": float(best["full_mean_solve_time_sec"]),
                "final_score": float(best["full_final_score"]),
            },
        },
        "baseline_v3_full": v3_m,
    }
    (out / "nsga2_v31_tune_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("best_v31:", summary["best_v31"])
    print("baseline_v3_full:", v3_m)
    print("saved:", out)


if __name__ == "__main__":
    main()
