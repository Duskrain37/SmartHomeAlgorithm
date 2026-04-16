from visual.visual import setup_chinese_font, visualize_comprehensive_results
from src.pipeline.runner import ScenarioRunner


def main():
    """主程序入口"""
    setup_chinese_font()
    runner = ScenarioRunner()

    run_split = runner.run_settings.get("dataset_split")
    if isinstance(run_split, str):
        run_split = run_split.strip() or None
    else:
        run_split = None

    scenario_limit = runner.run_settings.get("scenario_limit")
    scenario_names = None
    if isinstance(scenario_limit, int) and scenario_limit > 0:
        scenario_names = runner.config_loader.list_scenarios(split=run_split)[:scenario_limit]

    all_results = runner.run_all_scenarios(
        scenario_names=scenario_names,
        split=run_split,
    )

    if all_results:
        scenario_sample_size = int(runner.run_settings.get("visualization_sample_scenarios", 10))
        sample_seed = int(runner.run_settings.get("global_seed", 2026))
        visualize_comprehensive_results(
            all_results,
            scenario_sample_size=scenario_sample_size,
            sample_seed=sample_seed,
        )

        print("\n" + "=" * 80)
        print("                     程序运行完成!")
        print("=" * 80)
    else:
        print("没有找到任何场景配置，请检查数据集 catalog 或场景目录配置")


if __name__ == "__main__":
    main()
