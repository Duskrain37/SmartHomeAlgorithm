# 智能家居多用户优化项目

## 项目概述
本项目用于评估多个多用户智能家居控制的决策算法。
给定一个场景（设备 + 用户偏好），每个求解器输出设备设置和用户满意度评分。

仓库名：SmartHomeAlgorithm
用途：2026毕业设计

## 运行入口
- 运行所有配置步骤：`python main.py`
- 核心实现入口：`src/app.py`（根目录的 `main.py` 为兼容性 shim）

## 核心工作流
1. 从 `config/` 加载数据集和场景索引。
2. 从 `config/solver_settings.json` 构建启用的求解器。
3. 将每个场景交由每个求解器求解。
4. 将运行记录保存到 `outputs/runs/`。
5. 生成可视化比较图表。

## 文件夹说明
- `config/`：运行时设置与数据集元信息
- `core/`：领域模型（场景、用户、设备）
- `solvers/`：优化与基线算法
- `src/`：主要源码树（app + pipeline）
- `src/pipeline/runner.py`：编排与运行记录
- `main.py`, `runner.py`：为旧的导入/命令保留的兼容 shim
- `visual/`：绘图与排名逻辑
- `experiments/`：数据生成与调参工具
- `tests/`：冒烟/回归/模型测试
- `utils/`：数据集/配置访问辅助函数
- `outputs/`：生成的产物

## 快速开始
1. 在 `config/solver_settings.json` 中选择数据集模式（`existing18`、`generated100`、`generated1000`）。
2. 在 `config/solver_settings.json` 中启用所需的求解器。
3. 运行 `python main.py`。

## 说明
- 默认主力优化求解器为 NSGA-II v3。
- 排名中包含用于大规模数据集选择的速度-质量综合分。

---

# Smart Home Multi-User Optimization Project

## Project Overview
This project evaluates multiple decision algorithms for multi-user smart-home control.
Given a scenario (devices + user preferences), each solver outputs device settings and user satisfaction scores.

## Main Entry
- Run all configured steps: `python main.py`
- Core implementation entry: `src/app.py` (root `main.py` is a compatibility shim)

## Core Workflow
1. Load dataset and scenario index from `config/`.
2. Build enabled solvers from `config/solver_settings.json`.
3. Run each scenario through each solver.
4. Save run records to `outputs/runs/`.
5. Generate visual comparison charts.

## Folder Guide
- `config/`: runtime settings and dataset metadata
- `core/`: domain models (scenario, user, device)
- `solvers/`: optimization and baseline algorithms
- `src/`: primary source tree (app + pipeline)
- `src/pipeline/runner.py`: orchestration and run recording
- `main.py`, `runner.py`: compatibility shims for legacy imports/commands
- `visual/`: plotting and ranking logic
- `experiments/`: data generation and tuning tools
- `tests/`: smoke/regression/model tests
- `utils/`: dataset/config access helpers
- `outputs/`: generated artifacts

## Quick Start
1. Select dataset mode in `config/solver_settings.json` (`existing18`, `generated100`, `generated1000`).
2. Enable desired solvers in `config/solver_settings.json`.
3. Run `python main.py`.

## Notes
- NSGA-II v3 is configured as default main optimization solver.
- Ranking includes speed-quality composite score for large-scale dataset selection.
