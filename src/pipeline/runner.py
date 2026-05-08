import json
from datetime import datetime
from pathlib import Path
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from core.scenario import DynamicScenario
from solvers.average_solver import SimpleAverageSolver
from solvers.ao_solver import AOSolver
from solvers.hho_solver import HHOSolver
from solvers.nsga2_quality_first_solver import RestartedNSGA2Solver
from solvers.nsga2_quantity_first_solver import NSGA2Solver
from solvers.nsga2_v2_solver import NSGA2V2Solver
from solvers.nsga2_v3_solver import NSGA2V3Solver
from solvers.nsga2_v31_solver import NSGA2V31Solver
from solvers.nsga2_v32_hybrid_solver import NSGA2V32HybridSolver
from solvers.priority_solver import PrioritySolver
from solvers.pso_solver import PSOSolver
from solvers.pso_nsga2_v3_hybrid_solver import PSONSGA2V3HybridSolver
from solvers.simulated_annealing_solver import SimulatedAnnealingSolver
from solvers.sma_solver import SMASolver
from solvers.weighted_ga_solver import WeightedGASolver
from utils.config_loader import ConfigLoader


DEFAULT_SOLVER_SETTINGS: Dict[str, Dict[str, Any]] = {
    # 交付阶段默认仅启用论文对比所需的 6 种算法
    "simple_average": {"enabled": True},
    "priority": {"enabled": True},
    "pso_nsga2_v3_hybrid": {
        "enabled": True,
        "pso_swarm_size": 24,
        "pso_max_iter": 16,
        "pso_w": 0.72,
        "pso_c1": 1.45,
        "pso_c2": 1.45,
        "elite_count": 8,
        "inject_ratio_min": 0.20,
        "inject_ratio_max": 0.35,
        "elite_neighbor_count": 2,
        "neighbor_noise_scale": 0.025,
        "diversity_min_dist": 0.075,
        "nsga_gen_bonus_max_ratio": 0.35,
        "nsga_pop_size": 20,
        "nsga_max_gen": 50,
        "seed_baselines": True,
        "early_stop_patience": 6,
        "early_stop_delta": 0.0003,
        "adaptive_budget": True,
        "random_seed": 2026,
    },
    "hho": {
        "enabled": True,
        "hawk_count": 24,
        "max_iter": 45,
        "random_seed": 2026,
    },
    "sma": {
        "enabled": True,
        "agent_count": 24,
        "max_iter": 45,
        "random_seed": 2026,
    },
    "ao": {
        "enabled": True,
        "agent_count": 24,
        "max_iter": 45,
        "random_seed": 2026,
    },

    # 其余算法默认关闭（如需对照可在 config/solver_settings.json 中开启）
    "nsga2": {"enabled": True, "pop_size": 20, "max_gen": 50},
    "nsga2_restarted": {
        "enabled": False,
        "pop_size": 20,
        "max_gen": 50,
        "restarts": 4,
        "base_seed": 2026,
    },
    "nsga2_v2": {
        "enabled": False,
        "pop_size": 24,
        "max_gen": 60,
        "seed_baselines": True,
    },
    "nsga2_v3": {
        "enabled": False,
        "pop_size": 24,
        "max_gen": 60,
        "seed_baselines": True,
        "early_stop_patience": 8,
        "early_stop_delta": 0.0001,
        "adaptive_budget": True,
    },
    "nsga2_v31": {
        "enabled": False,
        "pop_size": 24,
        "max_gen": 60,
        "seed_baselines": True,
        "early_stop_patience": 8,
        "early_stop_delta": 0.0001,
        "adaptive_budget": True,
        "cvar_alpha": 0.2,
        "stage1_min_floor": 0.35,
        "stage1_cvar_floor": 0.45,
        "weight_mean": 0.25,
        "weight_wmean": 0.10,
        "weight_min": 0.20,
        "weight_q20": 0.20,
        "weight_cvar": 0.25,
    },
    "nsga2_v32_hybrid": {
        "enabled": False,
        "pop_size": 20,
        "max_gen": 50,
        "seed_baselines": True,
        "early_stop_patience": 6,
        "early_stop_delta": 0.0003,
        "adaptive_budget": True,
        "cvar_alpha": 0.2,
        "stage1_min_floor": 0.3,
        "stage1_cvar_floor": 0.4,
        "weight_mean": 0.28,
        "weight_wmean": 0.12,
        "weight_min": 0.19,
        "weight_q20": 0.18,
        "weight_cvar": 0.23,
        "risk_min_trigger": 0.72,
        "risk_cvar_trigger": 0.78,
        "risk_q20_trigger": 0.76,
        "avg_drop_tolerance": 0.015,
    },
    "weighted_ga": {
        "enabled": False,
        "pop_size": 22,
        "max_gen": 45,
        "mutation_rate": 0.12,
        "random_seed": 2026,
    },
    "pso": {
        "enabled": True,
        "swarm_size": 24,
        "max_iter": 45,
        "w": 0.72,
        "c1": 1.45,
        "c2": 1.45,
        "random_seed": 2026,
    },
    "simulated_annealing": {
        "enabled": False,
        "max_iter": 900,
        "t0": 1.0,
        "alpha": 0.992,
        "step_ratio": 0.06,
        "random_seed": 2026,
    },
}

DEFAULT_RUN_SETTINGS: Dict[str, Any] = {
    "global_seed": 2026,
    "record_run": True,
    "record_dir": "outputs/runs",
    "dataset_mode": "18",
    "dataset_catalog_path": "config/datasets/catalog.json",
    "dataset_auto_generate_if_missing": True,
    "generated_dataset_target_count": 100,
    "generated_dataset_seed": 2026,
    "visualization_sample_scenarios": 10,
}


class ScenarioRunner:
    """场景运行器"""

    def __init__(
        self,
        config_loader: ConfigLoader = None,
        solver_settings_path: str = "config/solver_settings.json",
    ):
        self.solver_settings_path = Path(solver_settings_path)
        self.user_settings = self._load_user_settings()
        self.solver_settings = self._load_solver_settings(self.user_settings)
        self.run_settings = self._load_run_settings(self.user_settings)
        self.dataset_sample_count = 18
        self.config_loader = config_loader or self._build_config_loader()
        self.solvers = self._build_solvers()

    def _parse_dataset_mode(self) -> Tuple[int, str, str]:
        """解析 dataset_mode。

        新规则：
        - 1~18: 使用 existing_18，并随机抽取指定数量
        - 19~1000: 使用 generated_1000，并随机抽取指定数量
        """
        raw = self.run_settings.get("dataset_mode", "18")
        mode = str(raw).strip().lower()

        legacy = {
            "existing18": 18,
            "generated100": 100,
            "generated1000": 1000,
        }
        if mode in legacy:
            count = legacy[mode]
        else:
            try:
                count = int(mode)
            except ValueError:
                raise ValueError(
                    f"dataset_mode 非法: {raw}. 现仅支持 1~1000 的整数（字符串或数字均可）。"
                )

        if count < 1 or count > 1000:
            raise ValueError(f"dataset_mode 超出范围: {count}. 仅支持 1~1000。")

        dataset_id = "existing_18" if count <= 18 else "generated_1000"
        return count, dataset_id, mode

    def _build_config_loader(self) -> ConfigLoader:
        count, dataset_id, mode = self._parse_dataset_mode()
        self.dataset_sample_count = int(count)

        loader = ConfigLoader(
            catalog_path=str(self.run_settings.get("dataset_catalog_path", "config/datasets/catalog.json")),
            dataset_id=dataset_id,
        )

        if dataset_id.startswith("generated_") and bool(
            self.run_settings.get("dataset_auto_generate_if_missing", True)
        ):
            self._ensure_generated_dataset(loader, dataset_id=dataset_id)

        info = loader.get_active_dataset_info()
        print(
            "数据集模式: "
            f"{mode} -> 抽样数量={count} (dataset_id={info.get('dataset_id')}, "
            f"scenarios={info.get('config_dir')})"
        )
        return loader

    def _ensure_generated_dataset(self, loader: ConfigLoader, dataset_id: str) -> None:
        existing_count = len(loader.list_scenarios())
        default_target = 1000 if dataset_id == "generated_1000" else 100
        target_count = int(self.run_settings.get("generated_dataset_target_count", default_target))
        if existing_count >= target_count:
            return

        from experiments.generate_synthetic_dataset import generate_synthetic_dataset
        info = loader.get_active_dataset_info()
        scenario_dir = Path(str(info.get("config_dir", "")))
        index_path = Path(str(info.get("dataset_index_path", "")))
        bundle_path_raw = info.get("bundle_path")
        bundle_path = Path(str(bundle_path_raw)) if bundle_path_raw else scenario_dir.parent / "dataset_bundle.json"
        quality_report_json_path = scenario_dir.parent / "quality_report.json"
        quality_report_md_path = scenario_dir.parent / "quality_report.md"

        print(
            f"检测到 {dataset_id} 数据集不足: {existing_count}/{target_count}，开始自动生成..."
        )
        generate_synthetic_dataset(
            dataset_id=dataset_id,
            output_dir=scenario_dir,
            index_path=index_path,
            bundle_path=bundle_path,
            quality_report_json_path=quality_report_json_path,
            quality_report_md_path=quality_report_md_path,
            count=target_count,
            seed=int(self.run_settings.get("generated_dataset_seed", 2026)),
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            overwrite=True,
        )

    def _load_user_settings(self) -> Dict[str, Any]:
        if not self.solver_settings_path.exists():
            return {}

        with open(self.solver_settings_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_solver_settings(self, user_settings: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        settings: Dict[str, Dict[str, Any]] = {
            key: value.copy() for key, value in DEFAULT_SOLVER_SETTINGS.items()
        }

        for solver_key, default_conf in settings.items():
            override = user_settings.get(solver_key)
            if isinstance(override, dict):
                default_conf.update(override)

        return settings

    def _load_run_settings(self, user_settings: Dict[str, Any]) -> Dict[str, Any]:
        run_settings = DEFAULT_RUN_SETTINGS.copy()
        override = user_settings.get("run_control")
        if isinstance(override, dict):
            run_settings.update(override)
        return run_settings

    def _build_solvers(self) -> Dict[str, Any]:
        solvers: Dict[str, Any] = {}

        if self.solver_settings["simple_average"].get("enabled", True):
            solvers["AVG"] = SimpleAverageSolver()

        if self.solver_settings["priority"].get("enabled", True):
            solvers["PRI"] = PrioritySolver()

        nsga_conf = self.solver_settings["nsga2"]
        if nsga_conf.get("enabled", True):
            solvers["NSGA-II"] = NSGA2Solver(
                pop_size=int(nsga_conf.get("pop_size", 20)),
                max_gen=int(nsga_conf.get("max_gen", 50)),
            )

        nsga_restart_conf = self.solver_settings["nsga2_restarted"]
        if nsga_restart_conf.get("enabled", True):
            restart_seed = nsga_restart_conf.get("base_seed", self.run_settings["global_seed"])
            solvers["nsga2-qualityFirst"] = RestartedNSGA2Solver(
                pop_size=int(nsga_restart_conf.get("pop_size", 20)),
                max_gen=int(nsga_restart_conf.get("max_gen", 50)),
                restarts=int(nsga_restart_conf.get("restarts", 4)),
                base_seed=restart_seed,
            )

        nsga2_v2_conf = self.solver_settings["nsga2_v2"]
        if nsga2_v2_conf.get("enabled", True):
            solvers["NSGA-II v2"] = NSGA2V2Solver(
                pop_size=int(nsga2_v2_conf.get("pop_size", 24)),
                max_gen=int(nsga2_v2_conf.get("max_gen", 60)),
                seed_baselines=bool(nsga2_v2_conf.get("seed_baselines", True)),
            )

        nsga2_v3_conf = self.solver_settings["nsga2_v3"]
        if nsga2_v3_conf.get("enabled", True):
            solvers["NSGA-II v3"] = NSGA2V3Solver(
                pop_size=int(nsga2_v3_conf.get("pop_size", 24)),
                max_gen=int(nsga2_v3_conf.get("max_gen", 60)),
                seed_baselines=bool(nsga2_v3_conf.get("seed_baselines", True)),
                early_stop_patience=int(nsga2_v3_conf.get("early_stop_patience", 8)),
                early_stop_delta=float(nsga2_v3_conf.get("early_stop_delta", 1e-4)),
                adaptive_budget=bool(nsga2_v3_conf.get("adaptive_budget", True)),
            )

        nsga2_v31_conf = self.solver_settings["nsga2_v31"]
        if nsga2_v31_conf.get("enabled", False):
            solvers["NSGA-II v3.1"] = NSGA2V31Solver(
                pop_size=int(nsga2_v31_conf.get("pop_size", 24)),
                max_gen=int(nsga2_v31_conf.get("max_gen", 60)),
                seed_baselines=bool(nsga2_v31_conf.get("seed_baselines", True)),
                early_stop_patience=int(nsga2_v31_conf.get("early_stop_patience", 8)),
                early_stop_delta=float(nsga2_v31_conf.get("early_stop_delta", 1e-4)),
                adaptive_budget=bool(nsga2_v31_conf.get("adaptive_budget", True)),
                cvar_alpha=float(nsga2_v31_conf.get("cvar_alpha", 0.2)),
                stage1_min_floor=float(nsga2_v31_conf.get("stage1_min_floor", 0.35)),
                stage1_cvar_floor=float(nsga2_v31_conf.get("stage1_cvar_floor", 0.45)),
                weight_mean=float(nsga2_v31_conf.get("weight_mean", 0.25)),
                weight_wmean=float(nsga2_v31_conf.get("weight_wmean", 0.10)),
                weight_min=float(nsga2_v31_conf.get("weight_min", 0.20)),
                weight_q20=float(nsga2_v31_conf.get("weight_q20", 0.20)),
                weight_cvar=float(nsga2_v31_conf.get("weight_cvar", 0.25)),
            )

        nsga2_v32_conf = self.solver_settings["nsga2_v32_hybrid"]
        if nsga2_v32_conf.get("enabled", False):
            solvers["NSGA-II v3.2 Hybrid"] = NSGA2V32HybridSolver(
                pop_size=int(nsga2_v32_conf.get("pop_size", 20)),
                max_gen=int(nsga2_v32_conf.get("max_gen", 50)),
                seed_baselines=bool(nsga2_v32_conf.get("seed_baselines", True)),
                early_stop_patience=int(nsga2_v32_conf.get("early_stop_patience", 6)),
                early_stop_delta=float(nsga2_v32_conf.get("early_stop_delta", 3e-4)),
                adaptive_budget=bool(nsga2_v32_conf.get("adaptive_budget", True)),
                cvar_alpha=float(nsga2_v32_conf.get("cvar_alpha", 0.2)),
                stage1_min_floor=float(nsga2_v32_conf.get("stage1_min_floor", 0.3)),
                stage1_cvar_floor=float(nsga2_v32_conf.get("stage1_cvar_floor", 0.4)),
                weight_mean=float(nsga2_v32_conf.get("weight_mean", 0.28)),
                weight_wmean=float(nsga2_v32_conf.get("weight_wmean", 0.12)),
                weight_min=float(nsga2_v32_conf.get("weight_min", 0.19)),
                weight_q20=float(nsga2_v32_conf.get("weight_q20", 0.18)),
                weight_cvar=float(nsga2_v32_conf.get("weight_cvar", 0.23)),
                risk_min_trigger=float(nsga2_v32_conf.get("risk_min_trigger", 0.72)),
                risk_cvar_trigger=float(nsga2_v32_conf.get("risk_cvar_trigger", 0.78)),
                risk_q20_trigger=float(nsga2_v32_conf.get("risk_q20_trigger", 0.76)),
                avg_drop_tolerance=float(nsga2_v32_conf.get("avg_drop_tolerance", 0.015)),
            )

        weighted_ga_conf = self.solver_settings["weighted_ga"]
        if weighted_ga_conf.get("enabled", False):
            solvers["加权遗传算法"] = WeightedGASolver(
                pop_size=int(weighted_ga_conf.get("pop_size", 22)),
                max_gen=int(weighted_ga_conf.get("max_gen", 45)),
                mutation_rate=float(weighted_ga_conf.get("mutation_rate", 0.12)),
                random_seed=int(weighted_ga_conf.get("random_seed", self.run_settings["global_seed"])),
            )

        pso_conf = self.solver_settings["pso"]
        if pso_conf.get("enabled", False):
            solvers["PSO"] = PSOSolver(
                swarm_size=int(pso_conf.get("swarm_size", 24)),
                max_iter=int(pso_conf.get("max_iter", 45)),
                w=float(pso_conf.get("w", 0.72)),
                c1=float(pso_conf.get("c1", 1.45)),
                c2=float(pso_conf.get("c2", 1.45)),
                random_seed=int(pso_conf.get("random_seed", self.run_settings["global_seed"])),
            )

        pso_nsga_v3_conf = self.solver_settings["pso_nsga2_v3_hybrid"]
        if pso_nsga_v3_conf.get("enabled", False):
            solvers["P-N-H"] = PSONSGA2V3HybridSolver(
                pso_swarm_size=int(pso_nsga_v3_conf.get("pso_swarm_size", 24)),
                pso_max_iter=int(pso_nsga_v3_conf.get("pso_max_iter", 16)),
                pso_w=float(pso_nsga_v3_conf.get("pso_w", 0.72)),
                pso_c1=float(pso_nsga_v3_conf.get("pso_c1", 1.45)),
                pso_c2=float(pso_nsga_v3_conf.get("pso_c2", 1.45)),
                elite_count=int(pso_nsga_v3_conf.get("elite_count", 8)),
                inject_ratio_min=float(pso_nsga_v3_conf.get("inject_ratio_min", 0.20)),
                inject_ratio_max=float(pso_nsga_v3_conf.get("inject_ratio_max", 0.35)),
                elite_neighbor_count=int(pso_nsga_v3_conf.get("elite_neighbor_count", 2)),
                neighbor_noise_scale=float(pso_nsga_v3_conf.get("neighbor_noise_scale", 0.025)),
                diversity_min_dist=float(pso_nsga_v3_conf.get("diversity_min_dist", 0.075)),
                nsga_gen_bonus_max_ratio=float(
                    pso_nsga_v3_conf.get("nsga_gen_bonus_max_ratio", 0.35)
                ),
                nsga_pop_size=int(pso_nsga_v3_conf.get("nsga_pop_size", 20)),
                nsga_max_gen=int(pso_nsga_v3_conf.get("nsga_max_gen", 50)),
                seed_baselines=bool(pso_nsga_v3_conf.get("seed_baselines", True)),
                early_stop_patience=int(pso_nsga_v3_conf.get("early_stop_patience", 6)),
                early_stop_delta=float(pso_nsga_v3_conf.get("early_stop_delta", 3e-4)),
                adaptive_budget=bool(pso_nsga_v3_conf.get("adaptive_budget", True)),
                random_seed=int(
                    pso_nsga_v3_conf.get("random_seed", self.run_settings["global_seed"])
                ),
            )

        sa_conf = self.solver_settings["simulated_annealing"]
        if sa_conf.get("enabled", False):
            solvers["模拟退火"] = SimulatedAnnealingSolver(
                max_iter=int(sa_conf.get("max_iter", 900)),
                t0=float(sa_conf.get("t0", 1.0)),
                alpha=float(sa_conf.get("alpha", 0.992)),
                step_ratio=float(sa_conf.get("step_ratio", 0.06)),
                random_seed=int(sa_conf.get("random_seed", self.run_settings["global_seed"])),
            )

        hho_conf = self.solver_settings["hho"]
        if hho_conf.get("enabled", False):
            solvers["HHO"] = HHOSolver(
                hawk_count=int(hho_conf.get("hawk_count", 24)),
                max_iter=int(hho_conf.get("max_iter", 45)),
                random_seed=int(hho_conf.get("random_seed", self.run_settings["global_seed"])),
            )

        sma_conf = self.solver_settings["sma"]
        if sma_conf.get("enabled", False):
            solvers["SMA"] = SMASolver(
                agent_count=int(sma_conf.get("agent_count", 24)),
                max_iter=int(sma_conf.get("max_iter", 45)),
                random_seed=int(sma_conf.get("random_seed", self.run_settings["global_seed"])),
            )

        ao_conf = self.solver_settings["ao"]
        if ao_conf.get("enabled", False):
            solvers["AO"] = AOSolver(
                agent_count=int(ao_conf.get("agent_count", 24)),
                max_iter=int(ao_conf.get("max_iter", 45)),
                random_seed=int(ao_conf.get("random_seed", self.run_settings["global_seed"])),
            )

        if not solvers:
            raise ValueError("没有启用任何 solver，请检查 config/solver_settings.json")

        return solvers

    def run_single_scenario(
        self, scenario: DynamicScenario, solver_names: List[str] = None
    ) -> List[Dict[str, Any]]:
        if solver_names is None:
            solver_names = list(self.solvers.keys())

        print(f"\n处理场景: {scenario.scenario_name}")
        print(f"  设备数量: {scenario.get_device_count()}")
        print(f"  活跃用户: {scenario.get_active_users()}")
        print("-" * 50)

        results: List[Dict[str, Any]] = []
        for solver_name in solver_names:
            solver = self.solvers[solver_name]
            started = time.perf_counter()
            result = solver.solve(scenario)
            elapsed = time.perf_counter() - started
            if result:
                result["scenario"] = scenario.scenario_name
                result["solver_key"] = solver_name
                result["solve_time_sec"] = float(elapsed)
                # 中文注释：新增输出——每个设备的最终控制值，便于真实部署解释
                result["device_outputs"] = scenario.solution_to_device_values(
                    np.asarray(result.get("solution", []), dtype=float)
                )
                # 中文注释：新增输出——每位用户对各指标的感知值（距离加权后的结果）
                user_perceived: Dict[str, Dict[str, float]] = {}
                for uid in scenario.get_active_users():
                    user_perceived[uid] = scenario.compute_user_perceived_metrics(
                        uid, result["device_outputs"]
                    )
                result["user_perceived_metrics"] = user_perceived
                results.append(result)

                print(f"{result['method']}:")
                print(f"  设备设置: {self._format_solution(result['solution'], scenario)}")
                print(f"  用户满意度: {self._format_satisfactions(result['satisfactions'])}")
                print(f"  设备输出: {result['device_outputs']}")
                print(f"  平均满意度: {result['avg_satisfaction']:.3f}")
                print(f"  最差用户: {result['min_satisfaction']:.3f}")
                print(f"  求解耗时: {elapsed:.4f}s")
                cache_stats = result.get("cache_stats")
                if isinstance(cache_stats, dict):
                    print(
                        "  缓存命中率: "
                        f"{cache_stats.get('cache_hit_rate', 0.0):.2%} "
                        f"(节省评估约 {cache_stats.get('estimated_saved_ratio', 0.0):.2%})"
                    )

        return results

    def run_all_scenarios(
        self,
        scenario_names: List[str] = None,
        solver_names: List[str] = None,
        split: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        print("=" * 80)
        print("                      多场景综合算法性能比较")
        print("=" * 80)

        scenario_names, scenario_split_map = self._resolve_scenarios(
            scenario_names=scenario_names,
            split=split,
        )
        if split:
            print(f"数据集 split: {split}")

        seed = int(self.run_settings.get("global_seed", 2026))
        np.random.seed(seed)
        print(f"全局随机种子: {seed}")

        all_results: List[Dict[str, Any]] = []
        for scenario_name in scenario_names:
            try:
                config = self.config_loader.load_scenario(scenario_name)
                scenario = DynamicScenario.from_config(config)
                results = self.run_single_scenario(scenario, solver_names)
                scenario_split = scenario_split_map.get(scenario_name)
                if scenario_split:
                    for item in results:
                        item["split"] = scenario_split
                all_results.extend(results)
            except Exception as e:
                print(f"运行场景 {scenario_name} 失败: {e}")

        self._record_run(
            scenario_names=scenario_names,
            solver_names=solver_names or list(self.solvers.keys()),
            seed=seed,
            all_results=all_results,
            split=split,
            scenario_split_map=scenario_split_map,
        )

        return all_results

    def run_splits(
        self,
        splits: List[str],
        solver_names: List[str] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """按多个 split 分别运行并返回结果"""
        split_results: Dict[str, List[Dict[str, Any]]] = {}
        for split in splits:
            print("\n" + "#" * 80)
            print(f"运行 split: {split}")
            print("#" * 80)
            split_results[split] = self.run_all_scenarios(
                scenario_names=None,
                solver_names=solver_names,
                split=split,
            )
        return split_results

    def _resolve_scenarios(
        self,
        scenario_names: Optional[List[str]],
        split: Optional[str],
    ) -> Tuple[List[str], Dict[str, str]]:
        if scenario_names is not None:
            explicit_split = split or "custom"
            return scenario_names, {name: explicit_split for name in scenario_names}

        if split:
            names = self.config_loader.list_scenarios(split=split)
            return names, {name: split for name in names}

        names = self.config_loader.list_scenarios()
        target = int(getattr(self, "dataset_sample_count", len(names)))
        if target < len(names):
            seed = int(self.run_settings.get("global_seed", 2026))
            rng = np.random.default_rng(seed)
            names = sorted(rng.choice(names, size=target, replace=False).tolist())
            print(f"场景抽样: 从 {len(self.config_loader.list_scenarios())} 个候选中抽取 {len(names)} 个")
        return names, {name: "all" for name in names}

    def _record_run(
        self,
        scenario_names: List[str],
        solver_names: List[str],
        seed: int,
        all_results: List[Dict[str, Any]],
        split: Optional[str],
        scenario_split_map: Dict[str, str],
    ):
        if not bool(self.run_settings.get("record_run", True)):
            return

        record_dir = Path(self.run_settings.get("record_dir", "outputs/runs"))
        record_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now()
        filename = f"run_{now.strftime('%Y%m%d_%H%M%S_%f')}.json"
        record_path = record_dir / filename

        summary = []
        for item in all_results:
            summary.append(
                {
                    "scenario": item.get("scenario"),
                    "method": item.get("method"),
                    "avg_satisfaction": item.get("avg_satisfaction"),
                    "min_satisfaction": item.get("min_satisfaction"),
                    "user_count": item.get("user_count"),
                    "solve_time_sec": item.get("solve_time_sec"),
                    "cache_stats": item.get("cache_stats"),
                    "split": item.get("split") or scenario_split_map.get(item.get("scenario")),
                }
            )

        payload = {
            "timestamp": now.isoformat(timespec="seconds"),
            "seed": seed,
            "split": split,
            "dataset": self.config_loader.get_active_dataset_info(),
            "scenario_names": scenario_names,
            "scenario_split_map": scenario_split_map,
            "solver_names": solver_names,
            "solver_settings": self.solver_settings,
            "run_settings": self.run_settings,
            "result_count": len(all_results),
            "result_summary": summary,
            "cache_overview_by_method": self._aggregate_cache_overview(all_results),
            "split_metrics": self._aggregate_split_metrics(all_results, scenario_split_map),
        }

        with open(record_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        print(f"运行记录已保存: {record_path}")

    def _aggregate_cache_overview(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        overview: Dict[str, Dict[str, Any]] = {}
        for item in all_results:
            method = item.get("method", "unknown")
            cache = item.get("cache_stats")
            if not isinstance(cache, dict):
                continue

            acc = overview.setdefault(
                method,
                {
                    "runs": 0,
                    "cache_calls": 0,
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "estimated_saved_evaluations": 0,
                    "solve_time_sec_total": 0.0,
                },
            )
            acc["runs"] += 1
            acc["cache_calls"] += int(cache.get("cache_calls", 0))
            acc["cache_hits"] += int(cache.get("cache_hits", 0))
            acc["cache_misses"] += int(cache.get("cache_misses", 0))
            acc["estimated_saved_evaluations"] += int(
                cache.get("estimated_saved_evaluations", 0)
            )
            acc["solve_time_sec_total"] += float(item.get("solve_time_sec", 0.0))

        for method, acc in overview.items():
            calls = acc["cache_calls"]
            acc["cache_hit_rate"] = float(acc["cache_hits"] / calls) if calls else 0.0
            acc["estimated_saved_ratio"] = (
                float(acc["estimated_saved_evaluations"] / calls) if calls else 0.0
            )
            acc["avg_solve_time_sec"] = float(acc["solve_time_sec_total"] / acc["runs"])

        return overview

    def _aggregate_split_metrics(
        self,
        all_results: List[Dict[str, Any]],
        scenario_split_map: Dict[str, str],
    ) -> Dict[str, Any]:
        metrics: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for item in all_results:
            split = item.get("split") or scenario_split_map.get(item.get("scenario"), "unknown")
            method = item.get("method", "unknown")
            split_bucket = metrics.setdefault(split, {})
            acc = split_bucket.setdefault(
                method,
                {
                    "runs": 0,
                    "avg_satisfaction_sum": 0.0,
                    "min_satisfaction_sum": 0.0,
                    "solve_time_sec_sum": 0.0,
                },
            )

            acc["runs"] += 1
            acc["avg_satisfaction_sum"] += float(item.get("avg_satisfaction", 0.0))
            acc["min_satisfaction_sum"] += float(item.get("min_satisfaction", 0.0))
            acc["solve_time_sec_sum"] += float(item.get("solve_time_sec", 0.0))

        for split_name, methods in metrics.items():
            for method_name, acc in methods.items():
                runs = acc["runs"]
                acc["avg_satisfaction_mean"] = (
                    float(acc["avg_satisfaction_sum"] / runs) if runs else 0.0
                )
                acc["min_satisfaction_mean"] = (
                    float(acc["min_satisfaction_sum"] / runs) if runs else 0.0
                )
                acc["solve_time_sec_mean"] = (
                    float(acc["solve_time_sec_sum"] / runs) if runs else 0.0
                )

        return metrics

    def _format_solution(self, solution: List[float], scenario: DynamicScenario) -> str:
        devices = scenario.get_devices()
        parts = []
        for i, device_name in enumerate(devices):
            device = scenario.get_device(device_name)
            parts.append(f"{device_name}{solution[i]:.1f}{device.unit}")
        return ", ".join(parts)

    def _format_satisfactions(self, satisfactions: Dict[str, float]) -> str:
        return ", ".join([f"{uid}={sat:.3f}" for uid, sat in satisfactions.items()])


def run_comprehensive_comparison():
    runner = ScenarioRunner()
    return runner.run_all_scenarios()
