from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VISUAL_FILE = PROJECT_ROOT / "visual" / "visual.py"
spec = importlib.util.spec_from_file_location("visual_module", VISUAL_FILE)
if spec is None or spec.loader is None:
    raise ImportError(f"无法加载可视化模块: {VISUAL_FILE}")
visual_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visual_module)

_method_palette = visual_module._method_palette
_build_method_score_frame = visual_module._build_method_score_frame
plot_heatmap = visual_module.plot_heatmap
plot_method_metric_lines = visual_module.plot_method_metric_lines
plot_method_metric_table = visual_module.plot_method_metric_table
plot_scenario_comparison = visual_module.plot_scenario_comparison
plot_scenario_comparison_table = visual_module.plot_scenario_comparison_table
setup_chinese_font = visual_module.setup_chinese_font


def _load_run_payload(run_file: Path) -> Dict[str, Any]:
    with open(run_file, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"运行日志格式错误: {run_file}")
    return payload


def _latest_run_file(runs_dir: Path) -> Path:
    files = sorted(runs_dir.glob("run_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"未找到运行日志: {runs_dir}")
    return files[0]


def _build_summary_frames(payload: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = payload.get("result_summary", [])
    if not isinstance(rows, list) or not rows:
        raise ValueError("运行日志中缺少 result_summary 或为空。")

    summary_df = pd.DataFrame(rows)
    required_cols = {"scenario", "method", "avg_satisfaction", "min_satisfaction"}
    missing = [c for c in required_cols if c not in summary_df.columns]
    if missing:
        raise ValueError(f"result_summary 缺少字段: {missing}")

    summary_df = summary_df.rename(
        columns={
            "scenario": "场景",
            "method": "方法",
            "avg_satisfaction": "平均满意度",
            "min_satisfaction": "最差保障",
            "solve_time_sec": "求解耗时",
        }
    )

    avg_df = summary_df[["场景", "方法", "平均满意度"]].copy()
    pivot_table = avg_df.pivot_table(values="平均满意度", index="场景", columns="方法", aggfunc="mean").round(3)
    return summary_df, avg_df, pivot_table


def _build_compat_for_score(summary_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    # 复用 visual.py 的统一评分逻辑：
    # 1) 用最差保障构造“按场景的用户最低满意度”代理数据；
    # 2) 用求解耗时恢复每条 method-scenario 的时间统计。
    proxy_df = summary_df[["场景", "方法", "最差保障"]].copy()
    proxy_df["用户"] = "worst_case"
    proxy_df["满意度"] = proxy_df["最差保障"]
    proxy_df = proxy_df[["场景", "方法", "用户", "满意度"]]

    all_results = []
    for _, row in summary_df.iterrows():
        all_results.append(
            {
                "scenario": row["场景"],
                "method": row["方法"],
                "solve_time_sec": float(row.get("求解耗时", 0.0)),
            }
        )
    return proxy_df, all_results


def _print_summary(summary_df: pd.DataFrame, score_df: pd.DataFrame) -> None:
    print("\n" + "=" * 88)
    print("Runs 日志可视化概览")
    print("=" * 88)
    print(f"场景数量: {summary_df['场景'].nunique()}")
    print(f"方法数量: {summary_df['方法'].nunique()}")
    print(f"记录条数: {len(summary_df)}")

    ranked = score_df.sort_values("综合得分", ascending=False)
    print("\n整体平均满意度（跨场景）:")
    for _, row in ranked.iterrows():
        print(f"- {row['方法']}: {row['平均满意度']:.3f}")
    print("=" * 88)


def _sample_scenarios(avg_df: pd.DataFrame, sample_seed: int, sample_size: int) -> List[str]:
    scenarios = sorted(avg_df["场景"].unique().tolist())
    if len(scenarios) <= sample_size:
        return scenarios

    rng = np.random.default_rng(sample_seed)
    return sorted(rng.choice(scenarios, size=sample_size, replace=False).tolist())


def visualize_from_run_record(
    run_file: Path,
    show_plots: bool = True,
    save_dir: Path | None = None,
    sample_seed: int = 2026,
) -> None:
    setup_chinese_font()
    payload = _load_run_payload(run_file)
    summary_df, avg_df, pivot_table = _build_summary_frames(payload)
    proxy_df, compat_results = _build_compat_for_score(summary_df)
    score_df = _build_method_score_frame(proxy_df, avg_df, compat_results)

    methods = sorted(avg_df["方法"].unique().tolist())
    scenario_sample_size = 5 if len(methods) >= 5 else 10
    sampled_scenarios = _sample_scenarios(avg_df, sample_seed=sample_seed, sample_size=scenario_sample_size)

    sampled_avg_df = avg_df[avg_df["场景"].isin(sampled_scenarios)].copy()
    sampled_pivot = sampled_avg_df.pivot_table(
        values="平均满意度", index="场景", columns="方法", aggfunc="mean"
    ).round(3)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    palette = _method_palette(methods)

    print(f"使用运行日志: {run_file}")
    print(f"场景可视化抽样: 从 {avg_df['场景'].nunique()} 个场景中随机选取 {len(sampled_scenarios)} 个")
    _print_summary(summary_df, score_df)

    # 图1：场景对比柱状图
    plot_scenario_comparison(
        sampled_avg_df,
        palette,
        save_path=str(save_dir / "scenario_comparison.png") if save_dir else None,
        show=show_plots,
    )

    # 图1-表：柱状图对应数据表
    plot_scenario_comparison_table(
        sampled_avg_df,
        save_path=str(save_dir / "scenario_comparison_table.png") if save_dir else None,
        show=show_plots,
    )

    # 图2：算法指标折线图（与 visual.py 保持同口径）
    plot_method_metric_lines(
        score_df,
        palette,
        save_path=str(save_dir / "method_metrics_line.png") if save_dir else None,
        show=show_plots,
    )

    # 图2-表：折线图对应数据表
    plot_method_metric_table(
        score_df,
        save_path=str(save_dir / "method_metrics_table.png") if save_dir else None,
        show=show_plots,
    )

    # 图3：热力图
    plot_heatmap(
        sampled_pivot,
        sampled_scenarios,
        methods,
        save_path=str(save_dir / "heatmap.png") if save_dir else None,
        show=show_plots,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="基于 runs 日志直接可视化（无需重跑主程序）")
    parser.add_argument("--run-file", type=str, default="", help="指定运行日志 JSON 文件路径")
    parser.add_argument("--runs-dir", type=str, default="outputs/runs", help="运行日志目录")
    parser.add_argument("--seed", type=int, default=2026, help="场景抽样随机种子")
    parser.add_argument("--no-show", action="store_true", help="仅保存图片，不弹窗显示")
    parser.add_argument(
        "--save-dir",
        type=str,
        default="",
        help="图片输出目录；默认输出到 outputs/runs_visual/<run文件名>/",
    )
    args = parser.parse_args()

    if args.run_file:
        run_file = Path(args.run_file)
    else:
        run_file = _latest_run_file(Path(args.runs_dir))

    if not run_file.is_absolute():
        run_file = PROJECT_ROOT / run_file

    if args.save_dir:
        save_dir = Path(args.save_dir)
        if not save_dir.is_absolute():
            save_dir = PROJECT_ROOT / save_dir
    else:
        save_dir = PROJECT_ROOT / "outputs" / "runs_visual" / run_file.stem

    visualize_from_run_record(
        run_file=run_file,
        show_plots=not args.no_show,
        save_dir=save_dir,
        sample_seed=int(args.seed),
    )

    print(f"\n图像已输出到: {save_dir}")


if __name__ == "__main__":
    main()
