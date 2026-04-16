from typing import List, Dict, Any, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def setup_chinese_font():
    """设置中文字体"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False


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


def _method_palette(methods: List[str]) -> Dict[str, str]:
    colors = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9"]
    return {method: colors[i % len(colors)] for i, method in enumerate(methods)}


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
    
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#f8fafc")
    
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
            alpha=0.9,
        )
        
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.01,
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    
    ax.set_title("各方法在不同场景的平均满意度", fontsize=14, fontweight="bold")
    ax.set_xlabel("场景", fontsize=12)
    ax.set_ylabel("平均满意度", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower right", fontsize=10, frameon=True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig


def plot_heatmap(
    pivot_table: pd.DataFrame,
    scenarios: List[str],
    methods: List[str],
    save_path: str = None,
    show: bool = True
):
    """图2：满意度热力图（场景 × 方法）"""
    fig, ax = plt.subplots(figsize=(10, max(6, len(scenarios) * 0.4)), facecolor="#f8fafc")
    
    heat = pivot_table.reindex(index=scenarios, columns=methods).fillna(np.nan)
    mat = heat.to_numpy()
    
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10, color="#0f172a")
    
    ax.set_title("满意度热力图（场景 × 方法）", fontsize=14, fontweight="bold")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_yticklabels(scenarios)
    
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("平均满意度", fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig


def plot_user_distribution(
    df: pd.DataFrame,
    methods: List[str],
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True
):
    """图3：用户满意度分布（箱线图）"""
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#f8fafc")
    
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
        patch.set_alpha(0.55)
    
    ax.set_title("用户满意度分布（箱线图）", fontsize=14, fontweight="bold")
    ax.set_ylabel("满意度", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.tick_params(axis="x", rotation=15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig


def plot_efficiency_fairness(
    df: pd.DataFrame,
    methods: List[str],
    palette: Dict[str, str],
    save_path: str = None,
    show: bool = True
):
    """图4：效率-公平性散点图（均值 vs 最差用户）"""
    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#f8fafc")
    
    method_stat = df.groupby("方法").agg(
        avg=("满意度", "mean"),
        worst=("满意度", "min"),
        std=("满意度", "std")
    )
    method_stat["std"] = method_stat["std"].fillna(0)
    
    for method in methods:
        row = method_stat.loc[method]
        ax.scatter(
            row["avg"],
            row["worst"],
            s=220 + row["std"] * 1800,
            color=palette[method],
            alpha=0.8,
            edgecolor="#0f172a",
            linewidth=0.8,
            label=method
        )
        ax.text(row["avg"] + 0.005, row["worst"] + 0.005, method, fontsize=9)
    
    ax.set_title("效率-公平性对比（均值 vs 最差用户）", fontsize=14, fontweight="bold")
    ax.set_xlabel("整体平均满意度", fontsize=12)
    ax.set_ylabel("最差用户满意度", fontsize=12)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.grid(linestyle="--", alpha=0.25)
    ax.legend(loc="lower right", fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig


def _rank_methods(
    df: pd.DataFrame,
    avg_df: pd.DataFrame,
    all_results: List[Dict[str, Any]],
) -> List[Tuple[str, Tuple[float, float, float, float, float, float]]]:
    method_scores = {}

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

    if mean_times:
        t_min = min(mean_times.values())
        t_max = max(mean_times.values())
    else:
        t_min, t_max = 0.0, 1.0

    def _normalize_speed(t: float) -> float:
        # time 越小速度越高，映射到 [0,1]
        if t_max <= t_min:
            return 1.0
        return float((t_max - t) / (t_max - t_min))

    for method in avg_df["方法"].unique():
        method_data = avg_df[avg_df["方法"] == method]
        avg_sat = float(method_data["平均满意度"].mean())
        stability = float(1 - method_data["平均满意度"].std(ddof=0))
        user_min_avg = float(df[df["方法"] == method].groupby("场景")["满意度"].min().mean())
        quality_score = avg_sat * 0.5 + stability * 0.25 + user_min_avg * 0.25
        mean_time = float(mean_times.get(method, 0.0))
        speed_score = _normalize_speed(mean_time)
        speed_quality_score = 0.7 * quality_score + 0.3 * speed_score
        method_scores[method] = (
            speed_quality_score,
            quality_score,
            avg_sat,
            stability,
            user_min_avg,
            mean_time,
        )
    return sorted(method_scores.items(), key=lambda x: x[1][0], reverse=True)


def visualize_comprehensive_results(
    all_results: List[Dict[str, Any]],
    show_plots: bool = True,
    save_dir: str = None,
    scenario_sample_size: int = 10,
    sample_seed: int = 2026,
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
    if len(scenarios) > scenario_sample_size:
        rng = np.random.default_rng(sample_seed)
        sampled_scenarios = sorted(
            rng.choice(scenarios, size=scenario_sample_size, replace=False).tolist()
        )
        print(
            f"场景可视化抽样: 从 {len(scenarios)} 个场景中随机选取 {len(sampled_scenarios)} 个用于前两张图"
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
    
    # 打印排名信息
    ranked_methods = _rank_methods(df, avg_df, all_results)
    print("\n" + "=" * 88)
    print("算法综合排名")
    print("=" * 88)
    print(
        f"{'排名':<6} {'方法':<24} {'速质综合分':<12} {'质量得分':<10} "
        f"{'平均满意度':<12} {'稳定性':<10} {'最差保障':<10} {'均时(s)':<10}"
    )
    print("-" * 88)
    for i, (method, (sq_score, q_score, avg_sat, stability, worst, mean_time)) in enumerate(ranked_methods, 1):
        print(
            f"{i:<6} {method:<24} {sq_score:<12.3f} {q_score:<10.3f} "
            f"{avg_sat:<12.3f} {stability:<10.3f} {worst:<10.3f} {mean_time:<10.3f}"
        )
    print("=" * 88)
    
    # 单独绘制每个图表
    print("\n正在生成图表...")
    
    # 图1：场景对比柱状图
    print("  - 生成场景对比图...")
    plot_scenario_comparison(
        sampled_avg_df, palette,
        save_path=f"{save_dir}/scenario_comparison.png" if save_dir else None,
        show=show_plots
    )
    
    # 图2：热力图
    print("  - 生成热力图...")
    plot_heatmap(
        sampled_pivot_table, sampled_scenarios, methods,
        save_path=f"{save_dir}/heatmap.png" if save_dir else None,
        show=show_plots
    )
    
    # 图3：箱线图
    print("  - 生成用户分布箱线图...")
    plot_user_distribution(
        df, methods, palette,
        save_path=f"{save_dir}/user_distribution.png" if save_dir else None,
        show=show_plots
    )
    
    # 图4：效率-公平性散点图
    print("  - 生成效率-公平性对比图...")
    plot_efficiency_fairness(
        df, methods, palette,
        save_path=f"{save_dir}/efficiency_fairness.png" if save_dir else None,
        show=show_plots
    )
    
    print("\n图表生成完成！")
    
    return df, pivot_table, ranked_methods