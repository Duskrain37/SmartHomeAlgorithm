# config/datasets 目录

## 目的
存放数据集目录与封装的合成数据集。

## 关键文件
- `catalog.json`：供运行时加载器使用的数据集注册表

## 数据集子文件夹
- `generated_100/`：合成数据集（100 个场景）
- `generated_1000/`：合成数据集（1000 个场景）

## 标准数据集产物
每个数据集文件夹应包含：
- `scenarios/`（可选的原始场景文件）
- `scenario_index.json`（划分/索引元数据）
- `dataset_bundle.json`（单文件封装数据集）
- `quality_report.json` 与 `quality_report.md`（科学质量检查）

---

# config/datasets Folder

## Purpose
Store dataset catalog and packaged synthetic datasets.

## Key Files
- `catalog.json`: dataset registry used by runtime loader

## Dataset Subfolders
- `generated_100/`: synthetic dataset (100 scenarios)
- `generated_1000/`: synthetic dataset (1000 scenarios)

## Standard Dataset Artifacts
Each dataset folder should contain:
- `scenarios/` (optional raw scenario files)
- `scenario_index.json` (split/index metadata)
- `dataset_bundle.json` (single-file packaged dataset)
- `quality_report.json` and `quality_report.md` (scientific quality checks)
