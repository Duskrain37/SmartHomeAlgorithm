# config/scenarios 目录

## 目的
存放手工创建的场景定义（JSON），通常用于基线演示与手动验证。

## 文件格式
每个场景 JSON 包含：
- `scenario_id`, `scenario_name`, `description`
- `devices` 列表：`name`, `range_min`, `range_max`, `unit`, `priority`
- `users` 列表：`id`, `role`, `preferences`, `sensitivity`, `weight`, 可选 `active`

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
- `devices` list: `name`, `range_min`, `range_max`, `unit`, `priority`
- `users` list: `id`, `role`, `preferences`, `sensitivity`, `weight`, optional `active`

## Usage
- Add a new JSON file to define a new handcrafted scenario.
- Register split metadata in `config/scenario_index.json` if needed for train/val/test workflows.
