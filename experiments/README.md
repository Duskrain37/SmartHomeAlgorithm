# experiments 目录

## 目的
研究与数据工程脚本（非核心运行入口）。

## 文件
- `generate_synthetic_dataset.py`：生成合成数据集 + 划分 + 封装 + 质量报告
- `auto_split_scenarios.py`：确定性划分分配工具
- `build_dataset_bundle.py`：将原始场景打包为单文件数据集
- `assess_dataset_quality.py`：科学质量检查与评分
- `tune_nsga2_v2_hyperparams.py`：NSGA-II v2 超参数搜索
- `tune_nsga2_v3_grid_hyperparams.py`：NSGA-II v3 网格调参（固定 100 场景）

## 用法
直接用 Python 运行脚本以准备或评估数据集。

---

# experiments Folder

## Purpose
Research and data-engineering scripts (not core runtime entry).

## Files
- `generate_synthetic_dataset.py`: generate synthetic dataset + split + bundle + quality report
- `auto_split_scenarios.py`: deterministic split assignment utility
- `build_dataset_bundle.py`: package raw scenarios into single-file dataset bundle
- `assess_dataset_quality.py`: scientific quality checks and scoring
- `tune_nsga2_v2_hyperparams.py`: NSGA-II v2 hyperparameter sweep
- `tune_nsga2_v3_grid_hyperparams.py`: NSGA-II v3 grid search (fixed 100-scenario set)

## Usage
Run scripts directly with Python to prepare or evaluate datasets.
