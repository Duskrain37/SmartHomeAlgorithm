# utils 目录（v1.4）

## 作用
配置与数据访问基础设施。

## 当前文件
- config_loader.py：配置、索引、场景/数据集加载
- dataset_api.py：按 split 迭代数据集接口

## 说明
runner 与 experiments 应优先复用本目录工具，避免重复读取逻辑。
