# solvers 目录（v1.4）

## 作用
实现基线、单目标元启发式与 NSGA 系列多目标求解器。

## 当前主要文件
- base_solver.py：统一接口
- scalar_metaheuristic_base.py：单目标元启发式公共骨架
- average_solver.py / priority_solver.py：基线方法
- weighted_ga_solver.py / pso_solver.py / simulated_annealing_solver.py / hho_solver.py / ao_solver.py / sma_solver.py
- nsga2_quantity_first_solver.py / nsga2_quality_first_solver.py / nsga2_v2_solver.py / nsga2_v3_solver.py
- nsga2_v31_solver.py / nsga2_v32_hybrid_solver.py
- pso_nsga2_v3_hybrid_solver.py

## 配置
所有算法启停与参数统一在 config/solver_settings.json 管理。
