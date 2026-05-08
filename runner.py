"""Compatibility shim.

This module is kept for backward compatibility.
New code should import from src.pipeline.runner.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from src.pipeline.runner import (  # noqa: F401
    DEFAULT_RUN_SETTINGS,
    DEFAULT_SOLVER_SETTINGS,
    ScenarioRunner,
    run_comprehensive_comparison,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="多场景算法对比运行器（论文实验数据生成）",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="从数据集随机抽取 N 个场景运行（0 表示使用配置中的 dataset_mode/全量逻辑）",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="",
        help="可选：按数据集 split 运行（train/val/test 或数据集索引中的 split 名）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖全局随机种子（默认使用 config/solver_settings.json -> run_control.global_seed）",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="不显示图形窗口（适合服务器/批处理）",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="不保存图与汇总（仍会记录 runs，取决于 run_control.record_run）",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="",
        help="图表保存目录（默认 outputs/figures/<timestamp>；配合 --no-save 关闭）",
    )
    return parser.parse_args()


def _pick_scenarios(
    runner: ScenarioRunner,
    sample_count: int,
    split: Optional[str],
    seed: int,
) -> Optional[list[str]]:
    if sample_count <= 0:
        return None

    all_names = runner.config_loader.list_scenarios(split=split) if split else runner.config_loader.list_scenarios()
    if sample_count >= len(all_names):
        return all_names

    rng = np.random.default_rng(seed)
    picked = rng.choice(all_names, size=sample_count, replace=False).tolist()
    return sorted(picked)


def main() -> int:
    args = _parse_args()

    from visual.visual import setup_chinese_font, visualize_comprehensive_results

    setup_chinese_font()
    runner = ScenarioRunner()

    if args.seed is not None:
        runner.run_settings["global_seed"] = int(args.seed)

    split = args.split.strip() or None
    seed = int(runner.run_settings.get("global_seed", 2026))
    scenario_names = _pick_scenarios(
        runner,
        sample_count=int(args.sample),
        split=split,
        seed=seed,
    )

    all_results = runner.run_all_scenarios(
        scenario_names=scenario_names,
        split=split,
    )

    if not all_results:
        print("没有找到可用结果，请检查数据集配置与场景目录")
        return 2

    save_dir = None
    if not bool(args.no_save):
        raw = args.save_dir.strip()
        if raw:
            save_dir = raw
        else:
            save_dir = str(Path("outputs") / "figures" / datetime.now().strftime("%Y%m%d_%H%M%S"))

    scenario_sample_size = int(runner.run_settings.get("visualization_sample_scenarios", 10))
    visualize_comprehensive_results(
        all_results,
        show_plots=not bool(args.no_gui),
        save_dir=save_dir,
        scenario_sample_size=scenario_sample_size,
        sample_seed=seed,
        make_plots=not (bool(args.no_gui) and bool(args.no_save)),
    )

    if save_dir:
        print(f"\nDONE: 图表已保存到 {save_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
