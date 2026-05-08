from typing import List, Dict, Any, Tuple
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd


def apply_academic_style():
    """统一设置学术风格绘图样式（质朴、科学、柔和、准确）。"""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#b0b0b0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.35,
            "axes.titlepad": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.0,
        }
    )


def setup_chinese_font():
    """设置中文字体"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    apply_academic_style()


def _save_figure(fig: plt.Figure, save_path: str, dpi: int = 600) -> None:
    """保存图：默认 PNG 600dpi，并同步导出 PDF/SVG 便于论文排版。"""
    if not save_path:
        return

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(str(path), dpi=int(dpi), bbox_inches="tight")
    if path.suffix.lower() == ".png":
        fig.savefig(str(path.with_suffix(".pdf")), bbox_inches="tight")
        fig.savefig(str(path.with_suffix(".svg")), bbox_inches="tight")


def _place_legend_lower_right(fig: plt.Figure, ax: plt.Axes) -> None:
    """图例放到图内右下角，并尽量避免遮挡曲线/数值。"""

    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return

    def _intersection_area(b1: Bbox, b2: Bbox) -> float:
        x0 = max(float(b1.x0), float(b2.x0))
        y0 = max(float(b1.y0), float(b2.y0))
        x1 = min(float(b1.x1), float(b2.x1))
        y1 = min(float(b1.y1), float(b2.y1))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return (x1 - x0) * (y1 - y0)

    def _has_overlap(legend_bbox_disp: Bbox) -> float:
        """返回与主要图元的“重叠评分”。0 表示未检测到重叠。"""

        score = 0.0
        renderer = fig.canvas.get_renderer()

        # 1) 条形图/箱线图等 patch 级别检测（bbox 相交）
        for patch in ax.patches:
            if not patch.get_visible():
                continue
            try:
                pb = patch.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if legend_bbox_disp.overlaps(pb):
                score += _intersection_area(legend_bbox_disp, pb)

        # 2) 文本标注（数值等）
        for txt in ax.texts:
            if not txt.get_visible():
                continue
            try:
                tb = txt.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if legend_bbox_disp.overlaps(tb):
                score += _intersection_area(legend_bbox_disp, tb)

        # 3) 折线等 line 级别检测（点落入 legend bbox）
        for line in ax.lines:
            if not line.get_visible():
                continue
            try:
                xdata, ydata = line.get_data(orig=False)
            except Exception:
                continue
            if xdata is None or ydata is None:
                continue
            x_arr = np.asarray(xdata, dtype=float)
            y_arr = np.asarray(ydata, dtype=float)
            if x_arr.size == 0:
                continue
            mask = np.isfinite(x_arr) & np.isfinite(y_arr)
            x_arr = x_arr[mask]
            y_arr = y_arr[mask]
            if x_arr.size == 0:
                continue

            # 既采样顶点，也采样线段中点，避免 legend 覆盖“线段但不覆盖点”的漏检
            pts = np.column_stack([x_arr, y_arr])
            if pts.shape[0] >= 2:
                mids = (pts[:-1] + pts[1:]) / 2.0
                pts = np.vstack([pts, mids])

            step = max(1, int(pts.shape[0] / 250))
            pts = pts[::step]
            pts_disp = ax.transData.transform(pts)
            inside = (
                (pts_disp[:, 0] >= legend_bbox_disp.x0)
                & (pts_disp[:, 0] <= legend_bbox_disp.x1)
                & (pts_disp[:, 1] >= legend_bbox_disp.y0)
                & (pts_disp[:, 1] <= legend_bbox_disp.y1)
            )
            if bool(np.any(inside)):
                # 点落入 legend 认为强重叠，给一个较大惩罚
                score += float(np.sum(inside)) * 1e6

        return float(score)

    # 初始：图内右下角（稍微往里收一点，避免贴边导致溢出到图外）
    legend = ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.985, 0.015),
        bbox_transform=ax.transAxes,
        frameon=True,
        framealpha=0.95,
        edgecolor="#444444",
        borderaxespad=0.6,
    )
    legend.set_draggable(False)

    # 需要 renderer 才能拿到 bbox
    try:
        fig.canvas.draw()
    except Exception:
        return

    # 在右下角附近做小范围“上移/左移”避让（保证仍在右下区域且在图内）
    renderer = fig.canvas.get_renderer()
    best_anchor = (0.985, 0.015)
    best_score = float("inf")

    # 优先上移，其次左移（更符合“右下角”直觉）
    shifts = np.linspace(0.0, 0.22, 12)
    for dy in shifts:
        for dx in shifts:
            anchor = (0.985 - float(dx), 0.015 + float(dy))
            legend.set_bbox_to_anchor(anchor, transform=ax.transAxes)
            fig.canvas.draw()
            lb = legend.get_window_extent(renderer=renderer)

            # 确保 legend bbox 在坐标轴内部（否则判很差）
            axb = ax.get_window_extent(renderer=renderer)
            if lb.x0 < axb.x0 or lb.x1 > axb.x1 or lb.y0 < axb.y0 or lb.y1 > axb.y1:
                score = float("inf")
            else:
                score = _has_overlap(lb)

            if score < best_score:
                best_score = score
                best_anchor = anchor

            # 找到完全不重叠的就停（最靠右下角的会最先命中）
            if best_score == 0.0:
                break
        if best_score == 0.0:
            break

    legend.set_bbox_to_anchor(best_anchor, transform=ax.transAxes)
    # 不再为外置图例预留布局空间


def _build_dataframe(all_results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in all_results:
        scenario = result.get("scenario", "未知场景")
        method = result.get("method", "未知方法")
        satisfactions = result.get("satisfactions", {})
        for user_id, sat in satisfactions.items():
            rows.append(
                {
                    "场景": scenario,
                    "方法": method,
                    "用户": user_id,
                    "满意度": float(sat),
                }
            )
    return pd.DataFrame(rows)


def _build_device_output_dataframe(all_results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in all_results:
        scenario = result.get("scenario", "未知场景")
        method = result.get("method", "未知方法")
        outputs = result.get("device_outputs", {})
        if not isinstance(outputs, dict):
            continue
        for device_name, value in outputs.items():
            lowered = str(device_name).lower()
            metric = "other"
            if "light" in lowered:
                metric = "light"
            elif "speaker" in lowered or "sound" in lowered or "volume" in lowered:
                metric = "sound"
            elif "ac" in lowered or "temp" in lowered:
                metric = "temperature"
            elif "humid" in lowered:
                metric = "humidity"
            rows.append(
                {
                    "场景": scenario,
                    "方法": method,
                    "设备": str(device_name),
                    "指标": metric,
                    "输出值": float(value),
                }
            )
    return pd.DataFrame(rows)


def _build_user_perceived_dataframe(all_results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in all_results:
        scenario = result.get("scenario", "未知场景")
        method = result.get("method", "未知方法")
        user_perceived = result.get("user_perceived_metrics", {})
        if not isinstance(user_perceived, dict):
            continue
        for user_id, metric_values in user_perceived.items():
            if not isinstance(metric_values, dict):
                continue
            for metric, value in metric_values.items():
                rows.append(
                    {
                        "场景": scenario,
                        "方法": method,
                        "用户": str(user_id),
                        "指标": str(metric),
                        "感知值": float(value),
                    }
                )
    return pd.DataFrame(rows)


def _method_palette(methods: List[str]) -> Dict[str, str]:
    """为每个算法分配唯一且稳定的颜色（避免循环复用导致重复）。"""

    method_list = list(methods)
    n = len(method_list)
    if n == 0:
        return {}

    # 优先使用对比度较好的离散色板
    tab20 = plt.get_cmap("tab20")
    base = list(getattr(tab20, "colors", []))
    if len(base) >= n:
        colors = base[:n]
    else:
        # 方法数超过 20 时，改用连续色板均匀采样保证唯一
        turbo = plt.get_cmap("turbo")
        colors = [turbo(i) for i in np.linspace(0.05, 0.95, n)]

    return {method: to_hex(colors[i]) for i, method in enumerate(method_list)}


def _print_summary(df: pd.DataFrame, avg_df: pd.DataFrame):
    print("\n" + "=" * 88)
    print("数据概览")
    print("=" * 88)
    print(f"记录条数: {len(df)}")
    print(f"场景数量: {df['场景'].nunique()}")
    print(f"方法数量: {df['方法'].nunique()}")
    print(f"用户数量: {df['用户'].nunique()}")

    overall = avg_df.groupby("方法", as_index=False)["平均满意度"].mean().sort_values(
        "平均满意度", ascending=False
    )
    print("\n整体平均满意度（跨场景）:")
    for _, row in overall.iterrows():
        print(f"- {row['方法']}: {row['平均满意度']:.3f}")
    print("=" * 88)


def plot_scenario_comparison(
    avg_df: pd.DataFrame, 
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True
):
    """图1：各方法在不同场景的平均满意度（分组柱状图）"""
    methods = avg_df["方法"].unique().tolist()
    scenarios = avg_df["场景"].unique().tolist()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(scenarios))
    width = 0.8 / max(1, len(methods))
    
    for idx, method in enumerate(methods):
        scores = []
        method_data = avg_df[avg_df["方法"] == method]
        for scene in scenarios:
            scene_data = method_data[method_data["场景"] == scene]
            scores.append(scene_data["平均满意度"].iloc[0] if not scene_data.empty else np.nan)
        
        bars = ax.bar(
            x + (idx - (len(methods) - 1) / 2) * width,
            scores,
            width=width,
            label=method,
            color=palette[method],
            alpha=0.95,
        )
    
    ax.set_title("各方法在不同场景的平均满意度")
    ax.set_xlabel("场景")
    ax.set_ylabel("平均满意度")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y")
    _place_legend_lower_right(fig, ax)
    
    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_heatmap(
    pivot_table: pd.DataFrame,
    scenarios: List[str],
    methods: List[str],
    save_path: str = None,
    show: bool = True
):
    """图2：满意度热力图（场景 × 方法）"""
    fig, ax = plt.subplots(figsize=(10, max(6, len(scenarios) * 0.4)))
    
    heat = pivot_table.reindex(index=scenarios, columns=methods).fillna(np.nan)
    mat = heat.to_numpy()

    finite_vals = mat[np.isfinite(mat)]
    if finite_vals.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin = float(np.min(finite_vals))
        vmax = float(np.max(finite_vals))
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + 1e-6

    # 使用柔和黄橙红色系，避免最大值颜色过深
    soft_cmap = LinearSegmentedColormap.from_list(
        "YlOrRdSoft",
        ["#fff7cf", "#f6d36f", "#f4a340", "#ef6a3a", "#e53935"],
    )
    ax.grid(False)
    im = ax.imshow(mat, aspect="auto", cmap=soft_cmap, vmin=vmin, vmax=vmax)
    
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=10, color="#0f172a")
    
    ax.set_title("满意度热力图（场景 × 方法）")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_yticklabels(scenarios)
    
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("平均满意度")
    
    plt.tight_layout()
    
    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_method_metric_lines(
    score_df: pd.DataFrame,
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True,
):
    """图3：综合得分-平均满意度-稳定性-最差保障折线图。"""
    if score_df.empty:
        return None

    metric_df = score_df.sort_values("综合得分", ascending=False).reset_index(drop=True)
    x = np.arange(len(metric_df))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        x,
        metric_df["综合得分"],
        marker="o",
        markersize=5,
        linewidth=2.2,
        label="综合得分",
        color="#111827",
        zorder=5,
    )
    ax.plot(x, metric_df["平均满意度"], marker="s", linewidth=2.0, label="平均满意度", color="#2563eb")
    ax.plot(x, metric_df["稳定性"], marker="^", linewidth=2.0, label="稳定性", color="#16a34a")
    ax.plot(x, metric_df["最差保障"], marker="v", linewidth=2.0, label="最差保障", color="#dc2626")

    ax.set_title("不同算法：综合得分与核心指标对比")
    ax.set_xlabel("算法")
    ax.set_ylabel("指标值")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_df["方法"].tolist(), rotation=20, ha="right")
    y_values = metric_df[["综合得分", "平均满意度", "稳定性", "最差保障"]].to_numpy()
    y_min = float(np.min(y_values))
    y_max = float(np.max(y_values))
    if y_max <= y_min:
        y_max = y_min + 1e-6
    else:
        y_max = min(1.02, y_max + 0.01)
    ax.set_ylim(y_min, y_max)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(True)
    _place_legend_lower_right(fig, ax)
    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_table_figure(
    table_df: pd.DataFrame,
    title: str,
    save_path: str = None,
    show: bool = True,
):
    """通用表格图输出。"""
    if table_df.empty:
        return None

    row_count = len(table_df)
    fig_height = max(3.2, 0.55 * row_count + 1.6)
    fig, ax = plt.subplots(figsize=(max(8, len(table_df.columns) * 1.7), fig_height))
    ax.axis("off")

    display_df = table_df.copy()
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.25)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#f0f0f0")
            cell.set_text_props(weight="bold", color="#111111")
        else:
            cell.set_facecolor("#ffffff")
        cell.set_edgecolor("#c7c7c7")
        cell.set_linewidth(0.6)

    ax.set_title(title, pad=12)
    plt.tight_layout()

    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_scenario_comparison_table(
    avg_df: pd.DataFrame,
    save_path: str = None,
    show: bool = True,
):
    """柱状图对应内容表格：场景 × 方法平均满意度。"""
    table_df = avg_df.pivot_table(
        values="平均满意度",
        index="场景",
        columns="方法",
        aggfunc="mean",
    ).reset_index()

    method_cols = [c for c in table_df.columns if c != "场景"]
    method_map = {
        "NSGA-II": "NSGA-II",
        "nsga2-quantityFirst": "NSGA-II",
        "PSO": "PSO",
        "粒子群优化": "PSO",
        # 新交付名（论文用）
        "AVG": "AVG",
        "PRI": "PRI",
        "P-N-H": "P-N-H",
        "HHO": "HHO",
        "SMA": "SMA",
        "AO": "AO",
        "NSGA-II v3": "v3",
        "NSGA-II v3.1": "v3.1",
        "NSGA-II v3.2 Hybrid": "v3.2H",
        "PSO+NSGA-II v3 Hybrid": "P-N-H",
        "粒子群优化": "PSO",
        "加权遗传算法": "WGA",
        "模拟退火": "SA",
        "优先级法": "PRI",
        "简单取平均": "AVG",
        "HHO(2019)": "HHO",
        "AO(2021)": "AO",
        "SMA(2020)": "SMA",
    }
    for i, col in enumerate(method_cols, 1):
        method_map.setdefault(col, f"M{i:02d}")

    table_df = table_df.rename(columns=method_map)
    table_df["场景"] = [f"S{i:02d}" for i in range(1, len(table_df) + 1)]
    table_df = table_df.rename(columns={"场景": "场景简称"})

    return plot_table_figure(
        table_df,
        title="柱状图对应数据表（场景简称 × 方法简称）",
        save_path=save_path,
        show=show,
    )


def plot_method_metric_table(
    score_df: pd.DataFrame,
    save_path: str = None,
    show: bool = True,
):
    """折线图对应内容表格：方法 × 核心指标。"""
    if score_df.empty:
        return None
    table_df = score_df.sort_values("综合得分", ascending=False).reset_index(drop=True)[
        ["方法", "综合得分", "平均满意度", "稳定性", "最差保障"]
    ]

    method_map = {
        "NSGA-II": "NSGA-II",
        "nsga2-quantityFirst": "NSGA-II",
        "PSO": "PSO",
        "粒子群优化": "PSO",
        # 新交付名（论文用）
        "AVG": "AVG",
        "PRI": "PRI",
        "P-N-H": "P-N-H",
        "HHO": "HHO",
        "SMA": "SMA",
        "AO": "AO",
        "NSGA-II v3": "v3",
        "NSGA-II v3.1": "v3.1",
        "NSGA-II v3.2 Hybrid": "v3.2H",
        "PSO+NSGA-II v3 Hybrid": "P-N-H",
        "粒子群优化": "PSO",
        "加权遗传算法": "WGA",
        "模拟退火": "SA",
        "优先级法": "PRI",
        "简单取平均": "AVG",
        "HHO(2019)": "HHO",
        "AO(2021)": "AO",
        "SMA(2020)": "SMA",
    }
    table_df["方法"] = table_df["方法"].map(lambda x: method_map.get(x, x))
    table_df = table_df.rename(columns={"方法": "方法简称"})

    return plot_table_figure(
        table_df,
        title="折线图对应数据表（方法简称 × 核心指标）",
        save_path=save_path,
        show=show,
    )


def plot_user_distribution(
    df: pd.DataFrame,
    methods: List[str],
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True
):
    """图3：用户满意度分布（箱线图）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    box_data = [df[df["方法"] == method]["满意度"].values for method in methods]
    
    box = ax.boxplot(
        box_data,
        labels=methods,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#ffffff", "markeredgecolor": "#111827"},
    )
    
    for patch, method in zip(box["boxes"], methods):
        patch.set_facecolor(palette[method])
        patch.set_alpha(0.50)
    
    ax.set_title("用户满意度分布（箱线图）")
    ax.set_ylabel("满意度")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y")
    ax.tick_params(axis="x", rotation=15)
    
    plt.tight_layout()
    
    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_device_output_distribution(
    device_df: pd.DataFrame,
    methods: List[str],
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True
):
    """图4：设备级输出分布图（按指标分面）"""
    if device_df.empty:
        return None

    metrics = [m for m in ["light", "sound", "temperature", "humidity", "other"] if m in device_df["指标"].unique()]
    n = len(metrics)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, max(6, rows * 4)))
    axes = np.array(axes).reshape(-1)

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        sub = device_df[device_df["指标"] == metric]
        box_data = [sub[sub["方法"] == method]["输出值"].values for method in methods]
        box = ax.boxplot(
            box_data,
            labels=methods,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "#ffffff", "markeredgecolor": "#111827"},
        )
        for patch, method in zip(box["boxes"], methods):
            patch.set_facecolor(palette[method])
            patch.set_alpha(0.50)
        ax.set_title(f"设备输出分布 - {metric}")
        ax.set_ylabel("设备输出值")
        ax.grid(axis="y")
        ax.tick_params(axis="x", rotation=15)

    for idx in range(n, len(axes)):
        axes[idx].axis("off")
    
    plt.tight_layout()
    
    plt.suptitle("设备级输出分布图", y=0.995)
    plt.tight_layout()

    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_user_perceived_distribution(
    perceived_df: pd.DataFrame,
    methods: List[str],
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True,
):
    """图5：用户感知值分布图（按指标分面）"""
    if perceived_df.empty:
        return None

    metric_order = ["light", "sound", "temperature", "humidity"]
    metrics = [m for m in metric_order if m in perceived_df["指标"].unique()]
    if not metrics:
        metrics = sorted(perceived_df["指标"].unique().tolist())

    n = len(metrics)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, max(6, rows * 4)))
    axes = np.array(axes).reshape(-1)

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        sub = perceived_df[perceived_df["指标"] == metric]
        box_data = [sub[sub["方法"] == method]["感知值"].values for method in methods]
        box = ax.boxplot(
            box_data,
            labels=methods,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "#ffffff", "markeredgecolor": "#111827"},
        )
        for patch, method in zip(box["boxes"], methods):
            patch.set_facecolor(palette[method])
            patch.set_alpha(0.50)
        ax.set_title(f"用户感知值分布 - {metric}")
        ax.set_ylabel("用户感知值")
        ax.grid(axis="y")
        ax.tick_params(axis="x", rotation=15)

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    plt.suptitle("用户感知值分布图", y=0.995)
    plt.tight_layout()

    if save_path:
        _save_figure(fig, save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def _build_method_score_frame(
    df: pd.DataFrame,
    avg_df: pd.DataFrame,
    all_results: List[Dict[str, Any]],
) -> pd.DataFrame:
    rows = []

    time_stats: Dict[str, List[float]] = {}
    for item in all_results:
        method = item.get("method")
        if not isinstance(method, str):
            continue
        solve_time = item.get("solve_time_sec")
        if solve_time is None:
            continue
        time_stats.setdefault(method, []).append(float(solve_time))

    mean_times: Dict[str, float] = {
        method: float(np.mean(values)) if values else 0.0
        for method, values in time_stats.items()
    }

    # 质量优先口径：只在明显过慢时施加轻惩罚，正常速度不计权重
    if mean_times:
        baseline_time = float(np.median(list(mean_times.values())))
    else:
        baseline_time = 0.1

    slow_threshold = max(0.001, 2.0 * baseline_time)

    def _slow_penalty(t: float) -> float:
        if t <= slow_threshold:
            return 0.0
        ratio = t / slow_threshold
        # 惩罚上限较小，避免速度喧宾夺主
        return float(min(0.08, 0.04 * (ratio - 1.0)))

    for method in avg_df["方法"].unique():
        method_data = avg_df[avg_df["方法"] == method]
        avg_sat = float(method_data["平均满意度"].mean())
        stability = float(1 - method_data["平均满意度"].std(ddof=0))
        user_min_avg = float(df[df["方法"] == method].groupby("场景")["满意度"].min().mean())
        quality_score = avg_sat * 0.5 + stability * 0.25 + user_min_avg * 0.25
        mean_time = float(mean_times.get(method, 0.0))
        penalty = _slow_penalty(mean_time)
        final_score = quality_score - penalty
        rows.append(
            {
                "方法": method,
                "综合得分": final_score,
                "质量得分": quality_score,
                "平均满意度": avg_sat,
                "稳定性": stability,
                "最差保障": user_min_avg,
                "均时(s)": mean_time,
                "超慢惩罚": penalty,
            }
        )
    return pd.DataFrame(rows).sort_values("综合得分", ascending=False).reset_index(drop=True)


def _rank_methods(
    df: pd.DataFrame,
    avg_df: pd.DataFrame,
    all_results: List[Dict[str, Any]],
) -> List[Tuple[str, Tuple[float, float, float, float, float, float, float]]]:
    score_df = _build_method_score_frame(df, avg_df, all_results)
    ranked = []
    for _, row in score_df.iterrows():
        ranked.append(
            (
                row["方法"],
                (
                    float(row["综合得分"]),
                    float(row["质量得分"]),
                    float(row["平均满意度"]),
                    float(row["稳定性"]),
                    float(row["最差保障"]),
                    float(row["均时(s)"]),
                    float(row["超慢惩罚"]),
                ),
            )
        )
    return ranked


def visualize_comprehensive_results(
    all_results: List[Dict[str, Any]],
    show_plots: bool = True,
    save_dir: str = None,
    scenario_sample_size: int = 10,
    sample_seed: int = 2026,
    make_plots: bool = True,
):
    """
    可视化综合比较结果
    
    参数:
        all_results: 所有场景的运行结果
        show_plots: 是否显示图表（默认True）
        save_dir: 保存图表的目录，如果为None则不保存
    """
    if not all_results:
        print("没有可视化数据。")
        return pd.DataFrame(), pd.DataFrame(), []

    df = _build_dataframe(all_results)
    if df.empty:
        print("结果中没有用户满意度数据。")
        return df, pd.DataFrame(), []

    avg_df = df.groupby(["场景", "方法"], as_index=False)["满意度"].mean()
    avg_df.columns = ["场景", "方法", "平均满意度"]
    pivot_table = avg_df.pivot_table(values="平均满意度", index="场景", columns="方法", aggfunc="mean").round(3)

    methods = avg_df["方法"].unique().tolist()
    scenarios = avg_df["场景"].unique().tolist()
    palette = _method_palette(methods)

    sampled_scenarios = scenarios
    effective_sample_size = scenario_sample_size
    if len(methods) >= 5:
        effective_sample_size = 5

    if len(scenarios) > effective_sample_size:
        rng = np.random.default_rng(sample_seed)
        sampled_scenarios = sorted(
            rng.choice(scenarios, size=effective_sample_size, replace=False).tolist()
        )
        print(
            f"场景可视化抽样: 从 {len(scenarios)} 个场景中随机选取 {len(sampled_scenarios)} 个用于场景相关图表"
        )

    sampled_avg_df = avg_df[avg_df["场景"].isin(sampled_scenarios)].copy()
    sampled_pivot_table = sampled_avg_df.pivot_table(
        values="平均满意度",
        index="场景",
        columns="方法",
        aggfunc="mean",
    ).round(3)
    
    # 打印数据概览
    _print_summary(df, avg_df)
    
    # 打印排名信息（综合得分采用质量优先口径）
    score_df = _build_method_score_frame(df, avg_df, all_results)
    ranked_methods = _rank_methods(df, avg_df, all_results)
    print("\n" + "=" * 88)
    print("算法综合排名")
    print("=" * 88)
    print(
        f"{'排名':<6} {'方法':<24} {'综合得分':<12} "
        f"{'平均满意度':<12} {'稳定性':<10} {'最差保障':<10} {'均时(s)':<10} {'超慢惩罚':<10}"
    )
    print("-" * 88)
    for i, (method, (qf_score, _q_score, avg_sat, stability, worst, mean_time, penalty)) in enumerate(ranked_methods, 1):
        print(
            f"{i:<6} {method:<24} {qf_score:<12.3f} "
            f"{avg_sat:<12.3f} {stability:<10.3f} {worst:<10.3f} {mean_time:<10.3f} {penalty:<10.3f}"
        )
    print("-" * 88)
    print("指标说明:")
    print("1) 综合得分: 0.50*平均满意度 + 0.25*稳定性 + 0.25*最差保障 - 超慢惩罚")
    print("2) 平均满意度: 各场景平均满意度的跨场景均值，衡量整体体验。")
    print("3) 稳定性: 1 - std(场景平均满意度)，越高表示跨场景波动越小。")
    print("4) 最差保障: 各场景最差用户满意度的平均值，衡量尾部用户保障。")
    print("5) 均时(s): 每个算法在场景上的平均求解耗时（秒）。")
    print("6) 超慢惩罚: 仅当均时超过阈值(2*中位耗时)时生效，且惩罚上限较小。")
    print("=" * 88)
    
    if not make_plots:
        return df, pivot_table, ranked_methods

    # 单独绘制每个图表
    print("\n正在生成图表...")

    # 图1：场景对比柱状图
    print("  - 生成场景对比图...")
    plot_scenario_comparison(
        sampled_avg_df, palette,
        save_path=f"{save_dir}/scenario_comparison.png" if save_dir else None,
        show=show_plots
    )

    print("  - 生成柱状图数据表...")
    plot_scenario_comparison_table(
        sampled_avg_df,
        save_path=f"{save_dir}/scenario_comparison_table.png" if save_dir else None,
        show=show_plots,
    )

    # 图2：算法指标折线图
    print("  - 生成算法指标折线图...")
    plot_method_metric_lines(
        score_df, palette,
        save_path=f"{save_dir}/method_metrics_line.png" if save_dir else None,
        show=show_plots,
    )

    print("  - 生成折线图数据表...")
    plot_method_metric_table(
        score_df,
        save_path=f"{save_dir}/method_metrics_table.png" if save_dir else None,
        show=show_plots,
    )

    # 图3：热力图
    print("  - 生成热力图...")
    plot_heatmap(
        sampled_pivot_table, sampled_scenarios, methods,
        save_path=f"{save_dir}/heatmap.png" if save_dir else None,
        show=show_plots
    )

    print("\n图表生成完成！")
    
    return df, pivot_table, ranked_methods