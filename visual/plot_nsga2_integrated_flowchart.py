from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


AXIS_COLOR = "#374151"  # 深灰箭头与边框
GRID_COLOR = "#E5E7EB"
BLUE = "#1E3A8A"  # 深蓝强调块
TEXT = "#111827"


def setup_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def draw_round_box(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    face: str = "white",
    edge: str = AXIS_COLOR,
    text_color: str = TEXT,
    lw: float = 1.4,
    fs: float = 9.5,
    weight: str = "normal",
):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha="center", va="center", color=text_color, fontsize=fs, weight=weight, zorder=3)


def draw_diamond(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    face: str = "white",
    edge: str = AXIS_COLOR,
    fs: float = 9.2,
):
    pts = [
        (cx, cy + h / 2),
        (cx + w / 2, cy),
        (cx, cy - h / 2),
        (cx - w / 2, cy),
    ]
    poly = Polygon(pts, closed=True, facecolor=face, edgecolor=edge, linewidth=1.4, zorder=2)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", color=TEXT, fontsize=fs, zorder=3)


def arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str | None = None,
    rad: float = 0.0,
    lw: float = 1.3,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=lw,
        color=AXIS_COLOR,
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) / 2
        my = (p1[1] + p2[1]) / 2
        ax.text(mx, my + 0.015, label, fontsize=9, color=AXIS_COLOR, ha="center", va="center")


def plot_flowchart(dpi: int = 2000, auto_close_seconds: float = 0.0) -> None:
    setup_style()

    # 1:1 画幅，白底矢量风
    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("white")

    # 顶部主流程
    draw_round_box(
        ax,
        0.50,
        0.94,
        0.78,
        0.055,
        "热启动初始化种群（注入平均法解、优先级法解、个体偏好解）",
        fs=9.2,
    )
    draw_round_box(ax, 0.50, 0.865, 0.46, 0.052, "评估所有个体的目标向量 f(x) = -s(x)", fs=9.5)

    # 主循环标题（深蓝白字）
    draw_round_box(ax, 0.42, 0.79, 0.20, 0.050, "对每一代", face=BLUE, edge=BLUE, text_color="white", fs=10.0, weight="bold")

    # 循环内部四块（横向）
    y_loop = 0.70
    w_loop = 0.18
    h_loop = 0.085
    xs = [0.14, 0.34, 0.54, 0.74]
    labels = [
        "非支配排序：\n划分前沿层级 F1, F2, ...",
        "拥挤距离计算：\n各前沿密度估计",
        "锦标赛选择 + SBX交叉 +\n多项式变异 → 生成子代",
        "合并父代与子代，\n精英保留选择下一代",
    ]
    for x, lab in zip(xs, labels):
        draw_round_box(ax, x, y_loop, w_loop, h_loop, lab, fs=8.8)

    # 循环右侧监测块
    draw_round_box(ax, 0.90, 0.735, 0.18, 0.060, "自适应预算：\n按 N·M 复杂度调整 P、G", fs=8.6)
    draw_round_box(ax, 0.90, 0.655, 0.18, 0.060, "早停：\n检测连续 p 代改进量是否 < δ", fs=8.6)

    # 循环下方决策、后处理与输出
    draw_diamond(ax, 0.50, 0.545, 0.34, 0.11, "已收敛或达到最大代数？", fs=9.2)
    draw_round_box(ax, 0.50, 0.455, 0.22, 0.048, "获得 Pareto 前沿", fs=9.5)
    draw_diamond(ax, 0.50, 0.365, 0.42, 0.12, "尾部风险检查：s_min、q20、CVaR\n均高于阈值？", fs=9.0)

    draw_round_box(ax, 0.29, 0.265, 0.25, 0.060, "按综合评分选择部署解", fs=9.0)
    draw_round_box(ax, 0.71, 0.265, 0.36, 0.065, "切换至尾部强化评分选解，\n若平均满意度下降过大则回退", fs=8.8)

    draw_round_box(ax, 0.50, 0.16, 0.30, 0.055, "输出：部署解向量 x*", face=BLUE, edge=BLUE, text_color="white", fs=10.0, weight="bold")

    # 主干箭头
    arrow(ax, (0.50, 0.912), (0.50, 0.892))
    arrow(ax, (0.50, 0.838), (0.42, 0.815))
    arrow(ax, (0.42, 0.765), (0.42, 0.742))

    # 循环内箭头
    arrow(ax, (0.23, y_loop), (0.25, y_loop))
    arrow(ax, (0.43, y_loop), (0.45, y_loop))
    arrow(ax, (0.63, y_loop), (0.65, y_loop))

    # 循环到监测块
    arrow(ax, (0.52, 0.79), (0.81, 0.735), lw=1.1)
    arrow(ax, (0.90, 0.705), (0.90, 0.685), lw=1.1)

    # 进入收敛判定
    arrow(ax, (0.74, 0.658), (0.58, 0.585), lw=1.2)

    # 否：回环到循环顶部
    arrow(ax, (0.33, 0.545), (0.32, 0.79), label="否", rad=0.33, lw=1.2)

    # 是：向下
    arrow(ax, (0.50, 0.49), (0.50, 0.479), label="是")
    arrow(ax, (0.50, 0.431), (0.50, 0.425))
    arrow(ax, (0.50, 0.305), (0.50, 0.300))

    # 尾部风险分支
    arrow(ax, (0.41, 0.338), (0.29, 0.297), label="是")
    arrow(ax, (0.59, 0.338), (0.71, 0.297), label="否")

    # 两分支汇合到输出
    arrow(ax, (0.29, 0.235), (0.43, 0.185))
    arrow(ax, (0.71, 0.232), (0.57, 0.185))

    plt.tight_layout(pad=0.6)

    # 只输出不保存
    if auto_close_seconds > 0:
        plt.show(block=False)
        plt.pause(auto_close_seconds)
        plt.close(fig)
    else:
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制集成机制 NSGA-II 全流程图（仅显示不保存）")
    parser.add_argument("--dpi", type=int, default=2000, help="绘图 DPI")
    parser.add_argument(
        "--auto-close-seconds",
        type=float,
        default=0.0,
        help="自动关闭秒数；0 表示不自动关闭",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_flowchart(dpi=int(args.dpi), auto_close_seconds=float(args.auto_close_seconds))
    print("DONE: 已显示流程图（未保存文件）")


if __name__ == "__main__":
    main()
