# src 目录

## 目的
主要应用源码树（标准化结构）。

## 文件与子文件夹
- `app.py`：应用入口实现，由根目录的 `main.py` shim 调用
- `pipeline/`：编排管道模块

## 用法
- 优先通过 `src/` 下的模块进行导入。
- 根目录的兼容 shim 会继续保留。

---

# src Folder

## Purpose
Primary application source tree (standardized structure).

## Files and Subfolders
- `app.py`: application entry implementation used by root `main.py` shim
- `pipeline/`: orchestration pipeline modules

## Usage
- Preferred code imports should target modules under `src/`.
- Root-level shims are kept for backward compatibility.
