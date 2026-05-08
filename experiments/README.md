# experiments 目录（v1.4）

## 作用
存放数据工程、质量评估与调参脚本（非主入口）。

## 当前脚本
- generate_synthetic_dataset.py：合成数据集生成
- auto_split_scenarios.py：划分辅助
- build_dataset_bundle.py：数据集打包
- assess_dataset_quality.py：质量评估
- tune_nsga2_v2_hyperparams.py：v2 调参
- tune_nsga2_v3_grid_hyperparams.py：v3 网格调参
- tune_nsga2_v31_tail_grid.py：v3.1 尾部强化调参
- tune_pso_nsga2_v3_hybrid_grid.py：PSO+v3 Hybrid 网格调参
- tune_hybrid_narrow_50.py：混合策略窄范围调参（第一轮）
- tune_hybrid_narrow_50_round2.py：混合策略窄范围调参（第二轮）
- validate_hybrid_full100.py：混合策略全量验证

## 用法
直接运行对应脚本：python experiments/<script>.py
