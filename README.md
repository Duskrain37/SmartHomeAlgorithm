# 智能家居多用户优化项目（v1.4）

文档版本：v1.4
更新时间：2026-04-17

## 项目简介
本项目面向智能家居多用户冲突优化，支持手工场景与合成数据集，统一输出算法对比、运行记录和可视化结果。

## 当前入口
- 主入口：main.py
- 兼容入口：runner.py
- 应用主逻辑：src/app.py

## 当前核心目录
- config：运行配置、场景配置、数据集注册与索引
- core：设备/用户/场景领域模型与评估逻辑
- solvers：基线与元启发式算法实现
- src/pipeline：场景运行编排与结果记录
- visual：图表与综合评分可视化
- experiments：数据工程与调参脚本
- outputs：运行结果与调参产物
- tests：回归与冒烟测试

## 快速运行
1. 在 config/solver_settings.json 设置 dataset_mode（18/100/1000）及启用算法。
2. 运行：python main.py
3. 查看输出：outputs/runs、outputs/runs_visual、outputs/hyperparam_tuning

## v1.4 说明（中文）
- 综合评分口径统一为“质量优先 + 超慢轻惩罚”。
- 可视化柱状图与热力图文本统一保留三位小数。
- 新增/完善多种求解器与混合算法（含 PSO+NSGA-II v3 Hybrid、NSGA-II v3.1、v3.2 Hybrid）。
- 增加 from runs 日志直接复现可视化脚本：visual/visual_from_runs.py。
