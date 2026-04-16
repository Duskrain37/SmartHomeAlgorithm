from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from solvers.nsga2_v3_solver import NSGA2V3Solver
from utils.config_loader import ConfigLoader
from utils.dataset_api import ScenarioDataset


def setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class GridMetrics:
    pop_size: int
    max_gen: int
    early_stop_patience: int
    early_stop_delta: float
    adaptive_budget: bool
    avg_satisfaction: float
    worst_guarantee: float
    stability: float
    mean_solve_time_sec: float
    final_score: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "pop_size": self.pop_size,
            "max_gen": self.max_gen,
            "early_stop_patience": self.early_stop_patience,
            "early_stop_delta": self.early_stop_delta,
            "adaptive_budget": self.adaptive_budget,
            "avg_satisfaction": self.avg_satisfaction,
            "worst_guarantee": self.worst_guarantee,
            "stability": self.stability,
            "mean_solve_time_sec": self.mean_solve_time_sec,
            "final_score": self.final_score,
        }


def load_baseline_settings(settings_path: Path) -> Dict[str, object]:
    with open(settings_path, "r", encoding="utf-8") as f:
        settings = json.load(f)
    conf = settings.get("nsga2_v3", {})
    return {
        "pop_size": int(conf.get("pop_size", 24)),
        "max_gen": int(conf.get("max_gen", 60)),
        "seed_baselines": bool(conf.get("seed_baselines", True)),
        "early_stop_patience": int(conf.get("early_stop_patience", 8)),
        "early_stop_delta": float(conf.get("early_stop_delta", 1e-4)),
        "adaptive_budget": bool(conf.get("adaptive_budget", True)),
    }


def build_fixed_dataset() -> tuple[ScenarioDataset, List[str]]:
    loader = ConfigLoader(
        config_dir="config/datasets/generated_100/scenarios",
        dataset_index_path="config/datasets/generated_100/scenario_index.json",
    )
    dataset = ScenarioDataset(loader)
    scenario_names = sorted(dataset.list_scenario_names())
    if len(scenario_names) != 100:
        raise ValueError(
            f"调参要求固定 100 场景数据集，当前检测到 {len(scenario_names)} 个场景。"
        )
    return dataset, scenario_names


def evaluate_one_combo(
    dataset: ScenarioDataset,
    scenario_names: List[str],
    seed_baselines: bool,
    pop_size: int,
    max_gen: int,
    early_stop_patience: int,
    early_stop_delta: float,
    adaptive_budget: bool,
    base_seed: int = 2026,
) -> GridMetrics:
    avg_list: List[float] = []
    min_list: List[float] = []
    solve_time_list: List[float] = []

    for idx, (_, scenario) in enumerate(dataset.iter_dynamic_scenarios(scenario_names=scenario_names)):
        np.random.seed(base_seed + idx)
        solver = NSGA2V3Solver(
            pop_size=pop_size,
            max_gen=max_gen,
            seed_baselines=seed_baselines,
            early_stop_patience=early_stop_patience,
            early_stop_delta=early_stop_delta,
            adaptive_budget=adaptive_budget,
        )

        started = time.perf_counter()
        result = solver.solve(scenario)
        elapsed = time.perf_counter() - started

        avg_list.append(float(result["avg_satisfaction"]))
        min_list.append(float(result["min_satisfaction"]))
        solve_time_list.append(float(elapsed))

    avg_satisfaction = float(np.mean(avg_list)) if avg_list else 0.0
    worst_guarantee = float(np.mean(min_list)) if min_list else 0.0
    stability = float(1 - np.std(avg_list, ddof=0)) if avg_list else 0.0
    mean_solve_time = float(np.mean(solve_time_list)) if solve_time_list else 0.0

    # 参照 v2 的思路构造综合评分，并加入轻量速度项（越快越好）
    speed_score = 1.0 / (1.0 + mean_solve_time)
    final_score = 0.5 * avg_satisfaction + 0.3 * worst_guarantee + 0.1 * stability + 0.1 * speed_score

    return GridMetrics(
        pop_size=pop_size,
        max_gen=max_gen,
        early_stop_patience=early_stop_patience,
        early_stop_delta=early_stop_delta,
        adaptive_budget=adaptive_budget,
        avg_satisfaction=avg_satisfaction,
        worst_guarantee=worst_guarantee,
        stability=stability,
        mean_solve_time_sec=mean_solve_time,
        final_score=final_score,
    )


def run_grid_search(dataset: ScenarioDataset, scenario_names: List[str], baseline: Dict[str, object]) -> List[GridMetrics]:
    # 网格调参：所有组合都会被完整尝试
    pop_values = [20, 24]
    max_gen_values = [50, 60]
    patience_values = [6, 8]
    delta_values = [1e-4, 3e-4]
    adaptive_values = [True, False]

    all_combos = list(
        itertools.product(pop_values, max_gen_values, patience_values, delta_values, adaptive_values)
    )
    print(f"总组合数: {len(all_combos)}")
    print(f"固定评估场景数: {len(scenario_names)}")

    records: List[GridMetrics] = []
    for i, (pop_size, max_gen, patience, delta, adaptive) in enumerate(all_combos, start=1):
        print(
            f"[Grid {i:02d}/{len(all_combos)}] "
            f"pop={pop_size}, gen={max_gen}, patience={patience}, delta={delta}, adaptive={adaptive}"
        )
        metrics = evaluate_one_combo(
            dataset=dataset,
            scenario_names=scenario_names,
            seed_baselines=bool(baseline["seed_baselines"]),
            pop_size=pop_size,
            max_gen=max_gen,
            early_stop_patience=patience,
            early_stop_delta=delta,
            adaptive_budget=adaptive,
        )
        records.append(metrics)

    return records


def plot_grid_results(df: pd.DataFrame, output_png: Path) -> None:
    setup_chinese_font()

    fig, axes = plt.subplots(1, 3, figsize=(20, 5), constrained_layout=True)
    fig.suptitle("NSGA-II v3 网格调参结果（固定 100 场景）", fontsize=15, fontweight="bold")

    # 图1：得分-耗时散点
    scatter = axes[0].scatter(
        df["mean_solve_time_sec"],
        df["final_score"],
        c=df["pop_size"],
        cmap="viridis",
        s=70,
        alpha=0.85,
    )
    axes[0].set_title("综合得分 vs 平均耗时")
    axes[0].set_xlabel("mean_solve_time_sec")
    axes[0].set_ylabel("final_score")
    axes[0].grid(True, linestyle="--", alpha=0.25)
    cbar = fig.colorbar(scatter, ax=axes[0])
    cbar.set_label("pop_size")

    # 图2：pop_size x max_gen 热力图（其余维度取 best）
    heat = (
        df.sort_values("final_score", ascending=False)
        .groupby(["pop_size", "max_gen"], as_index=False)
        .first()
        .pivot(index="pop_size", columns="max_gen", values="final_score")
    )
    im = axes[1].imshow(heat.values, cmap="YlGnBu", aspect="auto")
    axes[1].set_title("pop_size/max_gen 最优得分热力图")
    axes[1].set_xticks(range(len(heat.columns)))
    axes[1].set_xticklabels(heat.columns)
    axes[1].set_yticks(range(len(heat.index)))
    axes[1].set_yticklabels(heat.index)
    axes[1].set_xlabel("max_gen")
    axes[1].set_ylabel("pop_size")
    for r in range(heat.shape[0]):
        for c in range(heat.shape[1]):
            axes[1].text(c, r, f"{heat.values[r, c]:.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # 图3：Top10 组合条形图
    top10 = df.nlargest(10, "final_score").reset_index(drop=True)
    labels = [
        f"p{r.pop_size}-g{r.max_gen}-pt{r.early_stop_patience}-d{r.early_stop_delta}-a{int(r.adaptive_budget)}"
        for _, r in top10.iterrows()
    ]
    axes[2].barh(range(len(top10)), top10["final_score"].iloc[::-1], color="#4C72B0")
    axes[2].set_yticks(range(len(top10)))
    axes[2].set_yticklabels(labels[::-1], fontsize=8)
    axes[2].set_title("Top10 组合（按 final_score）")
    axes[2].set_xlabel("final_score")
    axes[2].grid(True, axis="x", linestyle="--", alpha=0.25)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def save_outputs(records: List[GridMetrics], output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r.to_dict() for r in records]).sort_values("final_score", ascending=False)
    df.to_csv(output_dir / "nsga2_v3_grid_all.csv", index=False, encoding="utf-8-sig")

    best = df.iloc[0].to_dict()
    with open(output_dir / "nsga2_v3_grid_best.json", "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)

    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    settings_path = root / "config" / "solver_settings.json"
    baseline = load_baseline_settings(settings_path)
    dataset, scenario_names = build_fixed_dataset()

    print(
        "Baseline(NSGA-II v3): "
        f"pop_size={baseline['pop_size']}, max_gen={baseline['max_gen']}, "
        f"seed_baselines={baseline['seed_baselines']}, "
        f"early_stop_patience={baseline['early_stop_patience']}, "
        f"early_stop_delta={baseline['early_stop_delta']}, "
        f"adaptive_budget={baseline['adaptive_budget']}"
    )

    records = run_grid_search(dataset=dataset, scenario_names=scenario_names, baseline=baseline)
    out_dir = root / "outputs" / "hyperparam_tuning"
    df = save_outputs(records, out_dir)
    plot_grid_results(df, out_dir / "nsga2_v3_grid_summary.png")

    best = df.iloc[0]
    print("\n" + "=" * 90)
    print("NSGA-II v3 网格调参最佳组合")
    print("=" * 90)
    print(
        "best: "
        f"pop_size={int(best['pop_size'])}, max_gen={int(best['max_gen'])}, "
        f"early_stop_patience={int(best['early_stop_patience'])}, "
        f"early_stop_delta={best['early_stop_delta']}, "
        f"adaptive_budget={bool(best['adaptive_budget'])}, "
        f"final_score={best['final_score']:.4f}, "
        f"avg={best['avg_satisfaction']:.4f}, worst={best['worst_guarantee']:.4f}, "
        f"stability={best['stability']:.4f}, time={best['mean_solve_time_sec']:.4f}s"
    )
    print("=" * 90)
    print(f"结果文件已输出到: {out_dir}")


if __name__ == "__main__":
    main()
