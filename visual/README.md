# visual 目录

## 目的
用于可视化和求解器比较的排名输出。

## 文件
- `visual.py`：图表生成、摘要打印、排名计算

## 用法
由 `main.py` 在场景运行后调用。
当前行为：
- 对比场景 + 热力图使用抽样场景（默认 10）
- 用户满意度分布 + 设备级输出分布 + 用户感知值分布使用完整数据集

---

# visual Folder

## Purpose
Visualization and ranking output for solver comparison.

## Files
- `visual.py`: chart generation, summary printing, ranking computation

## Usage
Called by `main.py` after scenario runs.
Current behavior:
- scenario comparison + heatmap use sampled scenarios (default 10)
- user satisfaction distribution + device-output distribution + user-perceived distribution use full dataset
