# config 目录（v1.4）

## 作用
集中管理运行参数、求解器开关、场景索引与数据集注册。

## 关键文件
- solver_settings.json：主运行配置（算法启停、参数、dataset_mode 等）
- scenario_index.json：手工场景索引与划分
- scenarios：手工场景 JSON
- datasets：合成数据集目录与 catalog

## 使用建议
- 统一在 solver_settings.json 调参，不在代码中硬编码运行策略。
- 切换数据规模优先改 dataset_mode。
