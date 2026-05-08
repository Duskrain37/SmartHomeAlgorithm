from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def configure_chinese_style() -> None:
    """配置中文显示与整体风格。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def prospect_value(m: np.ndarray, lamb: float = 2.25, alpha: float = 0.88, beta: float = 0.88) -> np.ndarray:
    """前景理论 S 形价值函数（收益凹、损失凸，且损失侧更陡）。

    为满足图示目标幅值：
    - m = 1 时约为 +0.9（收益侧）
    - m = -1 时约为 -2.25（损失侧）
    """
    gain_scale = 0.9
    out = np.zeros_like(m, dtype=float)
    pos = m >= 0
    neg = ~pos
    out[pos] = gain_scale * np.power(m[pos], alpha)
    out[neg] = -lamb * np.power(-m[neg], beta)
    return out


def plot_figure(output_base: Path, dpi: int = 2000) -> tuple[Path, Path]:
    configure_chinese_style()

    x = np.linspace(-1.0, 1.0, 1600)
    y = prospect_value(x)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)  # 1:1 画幅

    # 网格与背景
    ax.set_facecolor("white")
    ax.grid(True, color="#E5E7EB", linewidth=0.8)

    # 坐标范围与刻度
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-2.5, 1.0)
    ax.set_xticks(np.arange(-1.0, 1.01, 0.5))
    ax.set_yticks(np.arange(-2.5, 1.01, 0.5))

    # 坐标轴在原点交叉
    ax.spines["left"].set_position(("data", 0.0))
    ax.spines["bottom"].set_position(("data", 0.0))
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.spines["left"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 参考点竖虚线
    ax.axvline(0.0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)

    # 主曲线
    ax.plot(x, y, color="#1E3A8A", linewidth=2.4, zorder=3)

    # 原点空心圆标记
    ax.plot(
        0.0,
        0.0,
        marker="o",
        markersize=6,
        markerfacecolor="white",
        markeredgecolor="#1E3A8A",
        markeredgewidth=1.4,
        zorder=4,
    )

    # 标签（全部中文）
    ax.set_title("前景理论价值函数（S形）", fontsize=16, color="#111827", pad=16)
    # 坐标轴穿过原点后，手工放置标签可避免重叠。
    ax.text(
        0.98,
        0.08,
        "m（中心化满意度偏差）",
        fontsize=13,
        color="#111827",
        ha="right",
        va="bottom",
    )
    ax.text(
        0.04,
        0.98,
        "T(m)（主观价值）",
        fontsize=13,
        color="#111827",
        ha="left",
        va="top",
        rotation=90,
    )

    ax.tick_params(axis="both", colors="#374151", labelsize=11)

    # 区域注释
    ax.text(0.52, 0.72, "收益区间", fontsize=11, color="#4B5563")
    ax.text(-0.95, -2.1, "损失区间（λ=2.25）", fontsize=11, color="#4B5563")

    output_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_base.with_suffix(".png")
    svg_path = output_base.with_suffix(".svg")

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    return png_path, svg_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制前景理论 S 形价值函数图")
    parser.add_argument(
        "--output-base",
        type=str,
        default="outputs/figures/prospect_theory_s_curve",
        help="输出文件基础路径（不带扩展名）",
    )
    parser.add_argument("--dpi", type=int, default=2000, help="PNG 输出分辨率")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_base = Path(args.output_base)
    if not output_base.is_absolute():
        output_base = Path.cwd() / output_base

    png_path, svg_path = plot_figure(output_base=output_base, dpi=int(args.dpi))
    print("PNG", png_path)
    print("SVG", svg_path)


if __name__ == "__main__":
    main()
