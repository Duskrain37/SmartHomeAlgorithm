from __future__ import annotations

import argparse
import importlib.util
import json
import re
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

# 导入 visual.py 中的所有绘图函数和工具函数
_method_palette = visual_module._method_palette
_build_method_score_frame = visual_module._build_method_score_frame
_build_dataframe = visual_module._build_dataframe
plot_heatmap = visual_module.plot_heatmap
plot_method_metric_lines = visual_module.plot_method_metric_lines
plot_method_metric_table = visual_module.plot_method_metric_table
plot_scenario_comparison = visual_module.plot_scenario_comparison
plot_scenario_comparison_table = visual_module.plot_scenario_comparison_table
plot_user_distribution = visual_module.plot_user_distribution
plot_device_output_distribution = visual_module.plot_device_output_distribution
plot_user_perceived_distribution = visual_module.plot_user_perceived_distribution
setup_chinese_font = visual_module.setup_chinese_font

# 注意：visual.py 中图例位置已改为右下角，标签已改为"综合得分"


def _format_scenario_label(scenario_name: str) -> str:
    """生成场景简写标签（场景描述简写 + 编号）。

    示例：
    - "baby_care_200" -> "Baby_200"
    - "home_office_150" -> "Home_150"
    - "elderly_living_300" -> "Elderly_300"
    - "general_180" -> "General_180"
    """
    raw = str(scenario_name)
    match = re.search(r"(\d+)$", raw)
    number = match.group(1) if match else ""

    prefix = raw
    if match:
        prefix = raw[: match.start()].rstrip("_- ")

    tokens = [t for t in re.split(r"[_\-\s]+", prefix) if t]
    short = tokens[0] if tokens else prefix.strip()
    if short:
        if short.isascii():
            short = short[:1].upper() + short[1:]
    else:
        short = "Scenario"

    if number:
        return f"{short}_{number}"
    return short[:10]


def _apply_scenario_labels(df: pd.DataFrame, column: str = "场景") -> pd.DataFrame:
    """仅用于图表显示的场景简写替换。"""
    if column not in df.columns:
        return df

    df = df.copy()
    unique_scenarios = df[column].unique()
    mapping = {s: _format_scenario_label(s) for s in unique_scenarios}
    df[column] = df[column].map(mapping)
    return df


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
    """
    构建用于评分的数据结构，与 visual.py 保持一致。
    """
    # 构造代理 DataFrame（用于评分计算）
    proxy_df = summary_df[["场景", "方法", "最差保障"]].copy()
    proxy_df["用户"] = "worst_case"
    proxy_df["满意度"] = proxy_df["最差保障"]
    proxy_df = proxy_df[["场景", "方法", "用户", "满意度"]]

    # 构造 all_results 用于时间统计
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


def _build_full_dataframe_from_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    从摘要数据构建完整的用户级 DataFrame（用于箱线图等）。
    """
    rows = []
    for _, row in summary_df.iterrows():
        for _ in range(50):  # 模拟多个用户，使用平均满意度作为代理
            rows.append(
                {
                    "场景": row["场景"],
                    "方法": row["方法"],
                    "用户": f"user_{len(rows) % 30 + 1}",
                    "满意度": row["平均满意度"],
                }
            )
    return pd.DataFrame(rows)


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
    scenarios = avg_df["场景"].unique().tolist()
    if len(scenarios) <= sample_size:
        return scenarios

    rng = np.random.default_rng(sample_seed)
    return sorted(rng.choice(scenarios, size=sample_size, replace=False).tolist())


def visualize_from_run_record(
    run_file: Path,
    show_plots: bool = True,
    save_dir: Path | None = None,
    sample_seed: int = 2026,
    sample_size: int = 5,
) -> None:
    """
    基于运行日志文件进行可视化，与 visual.py 保持完全同步。
    
    参数:
        run_file: 运行日志 JSON 文件路径
        show_plots: 是否显示图表
        save_dir: 保存图表的目录
        sample_seed: 场景抽样随机种子
        sample_size: 抽样场景数量（当方法数>=5时使用5，否则使用10）
    """
    setup_chinese_font()
    payload = _load_run_payload(run_file)
    summary_df, avg_df, pivot_table = _build_summary_frames(payload)
    proxy_df, compat_results = _build_compat_for_score(summary_df)
    
    # 使用与 visual.py 完全一致的评分方法
    score_df = _build_method_score_frame(proxy_df, avg_df, compat_results)

    methods = avg_df["方法"].unique().tolist()
    
    # 确定抽样大小（与 visual.py 逻辑一致）
    scenario_sample_size = sample_size if len(methods) < 5 else 5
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

    # 图1：场景对比柱状图（场景名称简写显示）
    print("\n正在生成图表...")
    print("  - 生成场景对比图...")
    bar_avg_df = _apply_scenario_labels(sampled_avg_df, "场景")
    plot_scenario_comparison(
        bar_avg_df,
        palette,
        save_path=str(save_dir / "scenario_comparison.png") if save_dir else None,
        show=show_plots,
    )

    # 图1-表：柱状图对应数据表
    print("  - 生成柱状图数据表...")
    plot_scenario_comparison_table(
        sampled_avg_df,
        save_path=str(save_dir / "scenario_comparison_table.png") if save_dir else None,
        show=show_plots,
    )

    # 图2：算法指标折线图（与 visual.py 保持同口径，标签已改为"综合得分"）
    print("  - 生成算法指标折线图...")
    plot_method_metric_lines(
        score_df,
        palette,
        save_path=str(save_dir / "method_metrics_line.png") if save_dir else None,
        show=show_plots,
    )

    # 图2-表：折线图对应数据表
    print("  - 生成折线图数据表...")
    plot_method_metric_table(
        score_df,
        save_path=str(save_dir / "method_metrics_table.png") if save_dir else None,
        show=show_plots,
    )

    # 图3：热力图
    print("  - 生成热力图...")
    plot_heatmap(
        sampled_pivot,
        sampled_scenarios,
        methods,
        save_path=str(save_dir / "heatmap.png") if save_dir else None,
        show=show_plots,
    )

    # 额外可视化：用户满意度分布（需要模拟用户级数据）
    print("  - 生成用户满意度分布图...")
    full_df = _build_full_dataframe_from_summary(summary_df)
    plot_user_distribution(
        full_df,
        methods,
        palette,
        save_path=str(save_dir / "user_distribution.png") if save_dir else None,
        show=show_plots,
    )

    print("\n图表生成完成！")


def main() -> None:
    parser = argparse.ArgumentParser(description="基于 runs 日志直接可视化（无需重跑主程序）")
    parser.add_argument("--run-file", type=str, default="", help="指定运行日志 JSON 文件路径")
    parser.add_argument("--runs-dir", type=str, default="outputs/runs", help="运行日志目录")
    parser.add_argument("--seed", type=int, default=2026, help="场景抽样随机种子")
    parser.add_argument("--sample-size", type=int, default=5, help="抽样场景数量")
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
        sample_size=int(args.sample_size),
    )

    print(f"\n图像已输出到: {save_dir}")


if __name__ == "__main__":
    main()