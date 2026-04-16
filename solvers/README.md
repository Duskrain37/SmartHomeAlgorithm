# solvers 目录

## 目的
场景求解的算法层。

## 文件
- `base_solver.py`：通用求解器接口
- `average_solver.py`：基线平均策略
- `priority_solver.py`：基于优先级的策略
- `nsga2_quantity_first_solver.py`：NSGA-II 数量优先变体
- `nsga2_quality_first_solver.py`：NSGA-II 质量优先（多次重启）变体
- `nsga2_v2_solver.py`：NSGA-II v2 提升质量的变体
- `nsga2_v3_solver.py`：NSGA-II v3 提升速度的变体

## 用法
通过 `config/solver_settings.json` 启用或禁用求解器。
默认主力优化求解器为 NSGA-II v3。
运行时编排由 `src/pipeline/runner.py` 负责。

---

# solvers Folder

## Purpose
Algorithm layer for scenario solving.

## Files
- `base_solver.py`: common solver interface
- `average_solver.py`: baseline average strategy
- `priority_solver.py`: priority-weighted strategy
- `nsga2_quantity_first_solver.py`: NSGA-II quantity-first variant
- `nsga2_quality_first_solver.py`: NSGA-II quality-first (multi-restart) variant
- `nsga2_v2_solver.py`: NSGA-II v2 quality-improved variant
- `nsga2_v3_solver.py`: NSGA-II v3 speed-optimized variant

## Usage
Enable or disable solvers via `config/solver_settings.json`.
Default main optimization solver is NSGA-II v3.
Runtime orchestration is handled by `src/pipeline/runner.py`.
