# core 目录

## 目的
智能家居优化的领域模型层。

## 文件
- `device.py`：设备模型与范围操作
- `user.py`：用户偏好与满意度模型
- `scenario.py`：场景容器与解评估

## 用法
- 所有求解器实现应使用来自此层的 `DynamicScenario`。
- 将评估语义集中在此处，以避免求解器特定的偏差。

---

# core Folder

## Purpose
Domain model layer for smart-home optimization.

## Files
- `device.py`: device model and range operations
- `user.py`: user preference and satisfaction model
- `scenario.py`: scenario container and solution evaluation

## Usage
- All solver implementations should consume `DynamicScenario` from this layer.
- Keep evaluation semantics centralized here to avoid solver-specific drift.
