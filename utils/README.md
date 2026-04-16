# utils 目录

## 目的
用于配置和数据集访问的基础设施辅助函数。

## 文件
- `config_loader.py`：目录/索引/场景加载
- `dataset_api.py`：按划分的数据集迭代抽象

## 用法
在 runner/experiments 中使用这些辅助函数，而不是直接读取 JSON 文件。

---

# utils Folder

## Purpose
Infrastructure helpers for config and dataset access.

## Files
- `config_loader.py`: catalog/index/scenario loading
- `dataset_api.py`: dataset iteration abstraction by split

## Usage
Use these helpers in runner/experiments instead of directly reading JSON files.
