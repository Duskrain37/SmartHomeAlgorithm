# outputs/runs 目录

## 目的
存放 `ScenarioRunner` 导出的运行记录。

## 常见内容
每个运行 JSON 包含：
- 运行时间戳与随机种子
- 数据集元数据
- 求解器设置快照
- 每个结果的摘要（平均/最差满意度、求解时间、缓存统计）
- 聚合的缓存与划分指标

## 用法
使用这些记录进行求解器比较与回归跟踪。

---

# outputs/runs Folder

## Purpose
Store run records exported by `ScenarioRunner`.

## Typical Contents
Each run JSON contains:
- runtime timestamp and seed
- dataset metadata
- solver settings snapshot
- per-result summary (avg/min satisfaction, solve time, cache stats)
- aggregated cache and split metrics

## Usage
Use these records for solver comparison and regression tracking.
