# generated_100 数据集

## 目的
用于中等规模基准测试的 100 个场景合成数据集。

## 文件
- `scenario_index.json`：划分与元数据索引
- `dataset_bundle.json`：单文件可导入的数据集
- `quality_report.json`：机器可读的质量指标
- `quality_report.md`：可读的人类质量总结
- `scenarios/`：原始生成的场景 JSON 文件

## 用法
- 在 `config/solver_settings.json` 中选择 `dataset_mode=generated100`。
- 运行 `python main.py`。

---

# generated_100 Dataset

## Purpose
Synthetic dataset with 100 scenarios for moderate-scale benchmarking.

## Files
- `scenario_index.json`: split and metadata index
- `dataset_bundle.json`: single-file importable dataset
- `quality_report.json`: machine-readable quality metrics
- `quality_report.md`: human-readable quality summary
- `scenarios/`: raw generated scenario JSON files

## Usage
- Select `dataset_mode=generated100` in `config/solver_settings.json`.
- Run `python main.py`.
