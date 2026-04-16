from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solvers.nsga2_v2_solver import NSGA2V2Solver
from utils.config_loader import ConfigLoader
from utils.dataset_api import ScenarioDataset


def setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class EvalMetrics:
    pop_size: int
    max_gen: int
    restarts: int
    train_avg_satisfaction: float
    train_worst_guarantee: float
    train_stability: float
    val_avg_satisfaction: float
    val_worst_guarantee: float
    val_stability: float
    final_score: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "pop_size": self.pop_size,
            "max_gen": self.max_gen,
            "restarts": self.restarts,
            "train_avg_satisfaction": self.train_avg_satisfaction,
            "train_worst_guarantee": self.train_worst_guarantee,
            "train_stability": self.train_stability,
            "val_avg_satisfaction": self.val_avg_satisfaction,
            "val_worst_guarantee": self.val_worst_guarantee,
            "val_stability": self.val_stability,
            "final_score": self.final_score,
        }


def load_baseline_settings(settings_path: Path) -> Tuple[int, int, int]:
    with open(settings_path, "r", encoding="utf-8") as f:
        settings = json.load(f)
    conf = settings.get("nsga2_v2", {})
    pop_size = int(conf.get("pop_size", 24))
    max_gen = int(conf.get("max_gen", 60))
    restarts = int(conf.get("restarts", 1))
    return pop_size, max_gen, restarts


def evaluate_config(
    dataset: ScenarioDataset,
    split: str,
    pop_size: int,
    max_gen: int,
    restarts: int,
    base_seed: int = 2026,
) -> EvalMetrics:
    avg_list: List[float] = []
    min_list: List[float] = []

    for _, scenario in dataset.iter_dynamic_scenarios(split=split):

        best_result = None
        best_pick = -np.inf

        for r in range(restarts):
            np.random.seed(base_seed + r)
            solver = NSGA2V2Solver(
                pop_size=pop_size,
                max_gen=max_gen,
                seed_baselines=True,
            )
            result = solver.solve(scenario)
            pick_score = float(
                result.get(
                    "selection_score",
                    0.7 * result["avg_satisfaction"] + 0.3 * result["min_satisfaction"],
                )
            )
            if pick_score > best_pick:
                best_pick = pick_score
                best_result = result

        avg_list.append(float(best_result["avg_satisfaction"]))
        min_list.append(float(best_result["min_satisfaction"]))

    avg_satisfaction = float(np.mean(avg_list)) if avg_list else 0.0
    worst_guarantee = float(np.mean(min_list)) if min_list else 0.0
    stability = float(1 - np.std(avg_list, ddof=0)) if avg_list else 0.0

    return EvalMetrics(
        pop_size=pop_size,
        max_gen=max_gen,
        restarts=restarts,
        train_avg_satisfaction=avg_satisfaction,
        train_worst_guarantee=worst_guarantee,
        train_stability=stability,
        val_avg_satisfaction=0.0,
        val_worst_guarantee=0.0,
        val_stability=0.0,
        final_score=0.0,
    )


def evaluate_config_train_val(
    dataset: ScenarioDataset,
    pop_size: int,
    max_gen: int,
    restarts: int,
    base_seed: int = 2026,
) -> EvalMetrics:
    train_metrics = evaluate_config(
        dataset,
        split="train",
        pop_size=pop_size,
        max_gen=max_gen,
        restarts=restarts,
        base_seed=base_seed,
    )
    val_metrics = evaluate_config(
        dataset,
        split="val",
        pop_size=pop_size,
        max_gen=max_gen,
        restarts=restarts,
        base_seed=base_seed,
    )

    final_score = (
        0.5 * val_metrics.train_avg_satisfaction
        + 0.25 * val_metrics.train_stability
        + 0.25 * val_metrics.train_worst_guarantee
    )

    return EvalMetrics(
        pop_size=pop_size,
        max_gen=max_gen,
        restarts=restarts,
        train_avg_satisfaction=train_metrics.train_avg_satisfaction,
        train_worst_guarantee=train_metrics.train_worst_guarantee,
        train_stability=train_metrics.train_stability,
        val_avg_satisfaction=val_metrics.train_avg_satisfaction,
        val_worst_guarantee=val_metrics.train_worst_guarantee,
        val_stability=val_metrics.train_stability,
        final_score=final_score,
    )


def sweep_hyperparams(
    dataset: ScenarioDataset,
    baseline_pop: int,
    baseline_gen: int,
    baseline_restarts: int,
) -> Dict[str, List[EvalMetrics]]:
    results: Dict[str, List[EvalMetrics]] = {
        "pop_size": [],
        "max_gen": [],
        "restarts": [],
    }

    pop_values = [20, 30, 40, 50]
    gen_values = [50, 60, 70, 80, 90, 100]
    restart_values = [1, 2, 3, 4, 5]

    for p in pop_values:
        print(f"[Sweep pop_size] pop_size={p}, max_gen={baseline_gen}, restarts={baseline_restarts}")
        results["pop_size"].append(
            evaluate_config_train_val(
                dataset,
                p,
                baseline_gen,
                baseline_restarts,
            )
        )

    for g in gen_values:
        print(f"[Sweep max_gen] pop_size={baseline_pop}, max_gen={g}, restarts={baseline_restarts}")
        results["max_gen"].append(
            evaluate_config_train_val(
                dataset,
                baseline_pop,
                g,
                baseline_restarts,
            )
        )

    for r in restart_values:
        print(f"[Sweep restarts] pop_size={baseline_pop}, max_gen={baseline_gen}, restarts={r}")
        results["restarts"].append(
            evaluate_config_train_val(
                dataset,
                baseline_pop,
                baseline_gen,
                r,
            )
        )

    return results


def plot_sweep_results(
    sweep_results: Dict[str, List[EvalMetrics]],
    output_png: Path,
) -> None:
    setup_chinese_font()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    fig.suptitle("NSGA-II v2 超参数单因素调优结果", fontsize=15, fontweight="bold")

    def draw(ax, records: List[EvalMetrics], x_key: str, title: str):
        df = pd.DataFrame([r.to_dict() for r in records]).sort_values(x_key)
        x = df[x_key].values
        ax.plot(x, df["final_score"].values, marker="o", linewidth=2.5, label="最终得分")
        ax.plot(x, df["val_avg_satisfaction"].values, marker="s", linewidth=1.8, label="验证平均满意度")
        ax.plot(x, df["val_worst_guarantee"].values, marker="^", linewidth=1.8, label="验证最差保障")
        ax.plot(x, df["val_stability"].values, marker="D", linewidth=1.8, label="验证稳定性")
        ax.set_title(title)
        ax.set_xlabel(x_key)
        ax.set_ylabel("指标值")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.set_ylim(0, 1.02)

        best_row = df.iloc[df["final_score"].idxmax() - df.index.min()]
        ax.scatter(
            [best_row[x_key]],
            [best_row["final_score"]],
            s=120,
            color="red",
            zorder=5,
            label="最优最终得分",
        )

    draw(axes[0], sweep_results["pop_size"], "pop_size", "调 pop_size（其余固定）")
    draw(axes[1], sweep_results["max_gen"], "max_gen", "调 max_gen（其余固定）")
    draw(axes[2], sweep_results["restarts"], "restarts", "调 restarts（其余固定）")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def save_tables(
    sweep_results: Dict[str, List[EvalMetrics]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in sweep_results.items():
        df = pd.DataFrame([r.to_dict() for r in records])
        df = df.sort_values(name).reset_index(drop=True)
        df.to_csv(output_dir / f"nsga2_v2_sweep_{name}.csv", index=False, encoding="utf-8-sig")

    all_records = []
    for name, records in sweep_results.items():
        for r in records:
            row = r.to_dict()
            row["sweep_type"] = name
            all_records.append(row)
    pd.DataFrame(all_records).to_csv(
        output_dir / "nsga2_v2_sweep_all.csv",
        index=False,
        encoding="utf-8-sig",
    )


def print_best_summary(sweep_results: Dict[str, List[EvalMetrics]]) -> None:
    print("\n" + "=" * 90)
    print("NSGA-II v2 单因素调参最佳结果")
    print("=" * 90)
    for name, records in sweep_results.items():
        best = max(records, key=lambda x: x.final_score)
        print(
            f"[{name}] 最佳: pop_size={best.pop_size}, max_gen={best.max_gen}, restarts={best.restarts}, "
            f"final_score={best.final_score:.4f}, train_avg={best.train_avg_satisfaction:.4f}, "
            f"val_avg={best.val_avg_satisfaction:.4f}, val_worst={best.val_worst_guarantee:.4f}, "
            f"val_stability={best.val_stability:.4f}"
        )
    print("=" * 90)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    settings_path = root / "config" / "solver_settings.json"
    loader = ConfigLoader(
        catalog_path=str(root / "config" / "datasets" / "catalog.json"),
        dataset_id="existing_18",
    )
    dataset = ScenarioDataset(loader)
    train_scenario_names = sorted(dataset.list_scenario_names(split="train"))
    val_scenario_names = sorted(dataset.list_scenario_names(split="val"))

    if not train_scenario_names or not val_scenario_names:
        raise ValueError("缺少 train/val split，请检查 config/scenario_index.json")

    baseline_pop, baseline_gen, baseline_restarts = load_baseline_settings(settings_path)
    print(
        f"Baseline(NSGA-II v2): pop_size={baseline_pop}, max_gen={baseline_gen}, restarts={baseline_restarts}"
    )
    print(f"Train scenarios: {len(train_scenario_names)}")
    print(f"Val scenarios: {len(val_scenario_names)}")

    sweep_results = sweep_hyperparams(
        dataset,
        baseline_pop=baseline_pop,
        baseline_gen=baseline_gen,
        baseline_restarts=baseline_restarts,
    )

    out_dir = root / "outputs" / "hyperparam_tuning"
    save_tables(sweep_results, out_dir)
    plot_sweep_results(sweep_results, out_dir / "nsga2_v2_hyperparam_sweep.png")
    print_best_summary(sweep_results)
    print(f"\n结果文件已输出到: {out_dir}")


if __name__ == "__main__":
    main()
