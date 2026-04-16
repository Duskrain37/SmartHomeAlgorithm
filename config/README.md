# config 目录

## 目的
存放运行时控制、求解器超参数和数据集索引元数据。

## 关键文件
- `solver_settings.json`：主运行配置（数据集模式、求解器启用标志、超参数）
- `scenario_index.json`：手工场景的划分索引
- `scenarios/`：手工场景 JSON 文件
- `datasets/`：合成数据集目录与封装数据

## 用法
- 编辑 `solver_settings.json` 来切换数据集模式和启用的求解器。
- 将划分相关元数据保存在场景索引文件中；不要在代码中硬编码划分逻辑。

---

# config Folder

## Purpose
Store runtime control, solver hyperparameters, and dataset indexing metadata.

## Key Files
- `solver_settings.json`: main runtime config (dataset mode, solver enable flags, hyperparameters)
- `scenario_index.json`: split index for handcrafted scenarios
- `scenarios/`: handcrafted scenario JSON files
- `datasets/`: synthetic dataset catalog and packaged datasets

## Usage
- Edit `solver_settings.json` to switch dataset mode and enabled solvers.
- Keep split-related metadata in scenario index files; do not hardcode split logic in code.
