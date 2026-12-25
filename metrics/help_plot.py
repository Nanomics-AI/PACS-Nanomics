"""
HELP 前处理诊断图，仅展示筛选结果和 QC 统计。
"""

import numpy as np
from data.help import help_statistics

# 统一配色：主青绿、辅助橙、信息蓝、浅灰背景。
TEAL = "#2a9d8f"
CORAL = "#e76f51"
BLUE = "#457b9d"
GRAY = "#8492a6"
BAD = "#e9ecef"


def plot_help_matrix(heavy, meta, method, out, *, stats=None):
    """绘制相对强度热图和逐肽段 QC CV，返回图中各行对应的统计表。

    Args:
        heavy: processing_helps 返回的线性 AUC 矩阵。
        meta: 按进样 ID 索引的元数据，组别由 role 标识。
        method: 用于图标题的组合名称。
        out: PNG 文件路径。
        stats: 可选的逐肽段统计表，默认从筛选记录生成。
    """
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    qc = meta.loc[heavy.columns, "role"].eq("calibration")
    if stats is None:
        stats = help_statistics(heavy)
    log_auc = np.log2(heavy.loc[stats.index])
    delta = log_auc.sub(log_auc.median(axis=1), axis=0)
    fig = Figure(figsize=(14, 8.5), layout="constrained")
    ax, right = fig.subplots(
        1, 2, sharey=True, width_ratios=[3, 1], gridspec_kw={"wspace": 0.06}
    )
    fig.suptitle(
        f"{method}   ·   {len(stats)} 条 HELP   ·   {len(meta)} 次进样",
        fontsize=16,
        fontweight="bold",
        color="#1f2d3d",
    )

    cmap = colormaps["RdBu_r"].with_extremes(bad=BAD)
    im = ax.imshow(
        delta, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-2, vmax=2
    )
    cb = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        shrink=0.55,
        pad=0.06,
        extend="both",
        label="log2 AUC − 该 HELP 跨进样中位数",
        aspect=30,
    )
    cb.outline.set_visible(False)
    ax.set_title("相对强度", pad=16, fontsize=13, color="#1f2d3d")
    # QC 进样在热图顶边内侧用深色短刻度标记，紧贴绘图区、直观对照。
    qc_idx = np.flatnonzero(qc)
    ax.scatter(
        qc_idx,
        [0.005] * int(qc.sum()),
        transform=ax.get_yaxis_transform(),
        s=22,
        color=TEAL,
        clip_on=False,
        marker="^",
        linewidths=2.0,
    )
    ax.set_xlabel("进样序号（按元数据顺序）", fontsize=11)
    ax.set_ylabel("HELP 序号（按有效进样数降序）", fontsize=11)
    ax.tick_params(labelsize=9, colors="#475569")
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    # y 轴统一等间隔刻度，避免疏密不均。
    size = len(stats)
    n_ticks = min(size, 9)
    y_ticks = np.unique(np.linspace(0, size - 1, n_ticks, dtype=int))
    ax.set_yticks(y_ticks, labels=y_ticks + 1)
    n_cols = heavy.shape[1]
    x_ticks = np.unique(np.linspace(0, n_cols - 1, min(n_cols, 9), dtype=int))
    ax.set_xticks(x_ticks, labels=x_ticks + 1)

    # 右侧逐肽段 QC CV 散点：完整（实心）与部分缺失（空心）分开，y 轴含义与热图一致。
    full = stats.valid_runs.eq(len(meta))
    for mask, label, color, marker in [
        (full, "完整", TEAL, "o"),
        (~full, "部分缺失", CORAL, "s"),
    ]:
        if mask.any():
            right.scatter(
                stats.loc[mask, "QC_CV_pct"],
                np.flatnonzero(mask),
                color=color,
                s=20,
                marker=marker,
                alpha=0.85,
                label=label,
                edgecolors="none",
            )
    right.set_title("QC CV（线性 AUC）", pad=16, fontsize=13, color="#1f2d3d")
    right.set_xlabel("QC CV (%)", fontsize=11)
    right.set_ylabel("HELP 序号", fontsize=11)
    # sharey 会隐藏本轴刻度，这里手动恢复与热图一致的 y 刻度，便于两侧对照。
    right.set_yticks(y_ticks, labels=y_ticks + 1)
    right.set_xlim(left=0)
    right.grid(axis="both", alpha=0.15, color="#cbd5e1")
    right.tick_params(labelsize=9, colors="#475569")
    for spine in right.spines.values():
        spine.set_color("#cbd5e1")
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.savefig(out, dpi=160)
    return stats


def plot_help_summary(summary, out):
    """对比各方法的保留量、缺失率及阈值选择。

    Args:
        summary: 以方法名为索引的汇总表。
        out: PNG 文件路径。
    """
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, max(4, 0.72 * len(summary) + 1.8)), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    fig.suptitle("HELP 前处理方法对比", fontsize=16, fontweight="bold", color="#1f2d3d")
    rows = np.arange(len(summary))
    axes[0].set_yticks(rows, labels=summary.index)
    axes[0].invert_yaxis()
    for ax, key, title, color in zip(
        axes,
        ["retained", "missing_pct", "points"],
        ["保留 HELP 数", "矩阵缺失率", "实际扫描点阈值"],
        [TEAL, CORAL, BLUE],
    ):
        values = summary[key]
        bars = ax.barh(rows, values, height=0.55, color=color, alpha=0.9)
        labels = [f"{v:.2f}%" if key == "missing_pct" else str(v) for v in values]
        ax.bar_label(bars, labels=labels, padding=5, fontsize=10, color="#334155")
        ax.set_xlim(0, max(1, values.max()) * 1.4)
        ax.set_title(title, fontsize=13, color="#1f2d3d")
        ax.xaxis.set_visible(False)
        ax.tick_params(length=0, labelsize=10, colors="#475569")
        ax.spines[:].set_visible(False)
    fig.savefig(out, dpi=160)


PLOT_STYLE = {"font.family": "Microsoft YaHei", "axes.unicode_minus": False}


def export_diagnostics(out, name, heavy, meta, filter_spec, plot):
    """保存单组肽段统计，可选绘图，返回汇总行。

    Args:
        out: 本批次图表目录。
        name: 组合名。
        heavy: 当前组合的线性 HELP 矩阵。
        meta: 按进样编号索引的元数据。
        filter_spec: 基础质量筛选配置。
        plot: 是否同时生成 PNG。
    """
    out.mkdir(exist_ok=True, parents=True)
    stats = help_statistics(heavy)
    if plot:
        import matplotlib as mpl

        with mpl.rc_context(PLOT_STYLE):
            plot_help_matrix(heavy, meta, name, out / f"{name}.png", stats=stats)
    stats.insert(0, "row", np.arange(1, len(stats) + 1))
    stats.to_csv(out / f"{name}.csv")
    record = heavy.attrs["HELP_extraction"]
    return dict(
        retained=len(heavy),
        missing_pct=100 * heavy.isna().to_numpy().mean(),
        points=record["min_scan_points"],
        unstable=record["unstable"],
        quality_checked=filter_spec.check_quality,
        candidates=record["n_candidates"],
    )


def export_summary(out, rows, meta, plot):
    """输出各组合的汇总表和进样索引。

    Args:
        out: 图表目录。
        rows: 按组合名索引的汇总字典。
        meta: 进样元数据。
        plot: 是否绘制汇总图。
    """
    import pandas as pd

    summary = pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")
    summary.to_csv(out / "summary.csv")
    meta[["role", "plate"]].assign(column=np.arange(1, len(meta) + 1)).to_csv(
        out / "runs.csv"
    )
    if plot:
        import matplotlib as mpl

        with mpl.rc_context(PLOT_STYLE):
            plot_help_summary(summary, out / "summary.png")


# 测试一下
if __name__ == "main":
    pass
