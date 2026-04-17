# config/scenarios 目录（v1.4）

## 作用
存放手工定义场景 JSON，用于演示、回归验证和基准对比。

## 当前文件
包含 morning_rush、movie_night、vacation_away 等 18 个手工场景。

## 字段建议
- 基本信息：scenario_id、scenario_name、description
- devices：设备范围、优先级、位置等
- users：偏好、敏感度、权重、位置等
- ambient_state 与 perception_settings：环境基线与空间感知参数

## 备注
新增场景后，建议同步更新 config/scenario_index.json 的索引/划分。
