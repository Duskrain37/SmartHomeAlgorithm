# config/scenarios 目录

## 目的
存放手工创建的场景定义（JSON），通常用于基线演示与手动验证。

## 文件格式
每个场景 JSON 包含：
- `scenario_id`, `scenario_name`, `description`
- `devices` 列表：`name`, `device_type`, `range_min`, `range_max`, `unit`, `priority`, `position`, `effect_strength`
- `users` 列表：`id`, `role`, `preferences`, `sensitivity`, `weight`, 可选 `active`, `position`
- `ambient_state`：房间基线状态（如 `light/temperature/humidity/sound`）
- `perception_settings`：空间感知参数（按指标分别配置）

## 空间感知参数说明（perception_settings）
- `sigma`：距离衰减尺度。越大表示远处设备影响越明显。
- `p`：衰减陡峭度。越大表示近距离设备权重优势越明显。
- `distance_sensitive`：是否直接采用距离加权结果。
	- `true`：仅按同类设备距离加权（常用于光照/声音）
	- `false`：在距离加权基础上与环境基线融合（常用于温湿度）
- `eta_min`, `eta_max`, `lambda`（仅 `distance_sensitive=false` 时生效）：
	- `eta` 表示“设备局部影响占比”，定义为
		`eta = eta_min + (eta_max - eta_min) * exp(-r_nearest / lambda)`
	- 最终体感值：`s = (1 - eta) * ambient + eta * s_local`
	- 解释：离设备越近，`eta` 越大，体感越接近设备；离得越远，越接近房间基线。

## 建模公式（代码对应 `core/scenario.py`）
- 距离：`r = sqrt((x_u-x_d)^2 + (y_u-y_d)^2 + (z_u-z_d)^2)`
- 距离权重：`w_tilde = q * exp(-(r/sigma)^p)`
- 同类多设备局部感知：`s_local = sum(w_tilde * value_d) / (sum(w_tilde) + epsilon)`
- 温湿度融合：`s = (1-eta) * ambient + eta * s_local`

## 用法
- 添加新的 JSON 文件以定义新的手工场景。
- 如需用于训练/验证/测试流程，请在 `config/scenario_index.json` 中注册划分元数据。

---

# config/scenarios Folder

## Purpose
Store handcrafted scenario definitions (JSON), usually for baseline demos and manual validation.

## File Format
Each scenario JSON includes:
- `scenario_id`, `scenario_name`, `description`
- `devices` list: `name`, `device_type`, `range_min`, `range_max`, `unit`, `priority`, `position`, `effect_strength`
- `users` list: `id`, `role`, `preferences`, `sensitivity`, `weight`, optional `active`, `position`
- `ambient_state`: room-level baseline states (e.g., `light/temperature/humidity/sound`)
- `perception_settings`: spatial perception parameters by metric

## Perception Settings Quick Guide
- `sigma`: distance decay scale (larger means farther devices still matter)
- `p`: decay sharpness (larger means stronger near-device dominance)
- `distance_sensitive`:
	- `true`: use distance-weighted local value directly (typically light/sound)
	- `false`: blend local value with ambient baseline (typically temperature/humidity)
- `eta_min`, `eta_max`, `lambda` (for `distance_sensitive=false`):
	- `eta = eta_min + (eta_max - eta_min) * exp(-r_nearest / lambda)`
	- `s = (1 - eta) * ambient + eta * s_local`

## Core Formulas (`core/scenario.py`)
- distance: `r = sqrt((x_u-x_d)^2 + (y_u-y_d)^2 + (z_u-z_d)^2)`
- distance weight: `w_tilde = q * exp(-(r/sigma)^p)`
- local perceived value: `s_local = sum(w_tilde * value_d) / (sum(w_tilde) + epsilon)`
- ambient blend for temp/humidity: `s = (1-eta) * ambient + eta * s_local`

## Usage
- Add a new JSON file to define a new handcrafted scenario.
- Register split metadata in `config/scenario_index.json` if needed for train/val/test workflows.
