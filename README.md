# 智能家居多用户优化项目

## 项目概述
本项目用于多用户智能家居场景下的冲突优化，当前已升级为“空间感知多设备模型”：
- 一个场景中可包含多个同类型设备（多灯光、多发声设备、1-3 台空调等）
- 每个设备和每个用户均可配置三维坐标
- 用户对光照/声音的感知由同类型设备按距离加权得到
- 温湿度采用“环境基线 + 局部设备影响”融合模型

## 运行入口
- 运行全部流程：`python main.py`
- 核心入口实现：`src/app.py`（根目录 `main.py` 为兼容 shim）

## 核心建模（实现位于 `core/scenario.py`）
- 距离：`r = sqrt((x_u-x_d)^2 + (y_u-y_d)^2 + (z_u-z_d)^2)`
- 距离权重：`w~ = q * exp(-(r/sigma)^p)`
- 同类多设备感知值：`s_local = sum(w~ * v) / sum(w~)`
- 温湿度融合：`s = (1-eta)*ambient + eta*s_local`

## 输出结果
每个 solver 在每个场景会输出：
- 每用户综合满意度（原有）
- 平均满意度 / 最差满意度等统计（原有）
- 每设备最终输出值（新增，`device_outputs`）
- 每用户感知指标值（新增，`user_perceived_metrics`）

## 可视化图表（`visual/visual.py`）
- 场景对比柱状图
- 场景×方法热力图
- 用户满意度分布图
- 设备级输出分布图（新增）
- 用户感知值分布图（新增）

## 文件夹说明
- `config/`：场景与运行配置
- `core/`：领域模型与评估逻辑
- `solvers/`：优化和基线算法（NSGA-II v3 为默认主力）
- `src/`：应用与流程编排
- `visual/`：图表与排名
- `outputs/`：运行记录与实验产物（可清理后再生成）

## 快速开始
1. 在 `config/solver_settings.json` 设置 `run_control.dataset_mode`（`18` / `100` / `1000`）。
2. 配置启用的求解器。
3. 运行 `python main.py`。

---

# Smart Home Multi-User Optimization Project

## Overview
This project solves multi-user smart-home control conflicts and now uses a spatial multi-device model:
- multiple devices per metric type in one scenario (e.g., multiple lights/speakers and 1-3 ACs)
- 3D coordinates for both devices and users
- distance-weighted perceived values for light/sound
- ambient-local blending for temperature/humidity

## Entry
- Run full pipeline: `python main.py`
- Core implementation: `src/app.py` (root `main.py` is a compatibility shim)

## Core Modeling (`core/scenario.py`)
- distance: `r = sqrt((x_u-x_d)^2 + (y_u-y_d)^2 + (z_u-z_d)^2)`
- distance weight: `w~ = q * exp(-(r/sigma)^p)`
- local perceived value: `s_local = sum(w~ * v) / sum(w~)`
- ambient blend for temp/humidity: `s = (1-eta)*ambient + eta*s_local`

## Outputs
For each method and scenario:
- per-user final satisfaction (existing)
- aggregate stats such as mean/min satisfaction (existing)
- per-device control outputs (new, `device_outputs`)
- per-user perceived metric values (new, `user_perceived_metrics`)

## Visualizations (`visual/visual.py`)
- scenario comparison bar chart
- scenario-method heatmap
- user satisfaction distribution
- device-output distribution (new)
- user-perceived-value distribution (new)

## Quick Start
1. Set dataset mode in `config/solver_settings.json`.
2. Enable desired solvers.
3. Run `python main.py`.
