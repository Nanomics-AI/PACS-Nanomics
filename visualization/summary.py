"""常规报告的阶段质量、主成分及差异图。"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def plot_quality(table, title, path):
    """对比已计算的阶段指标，分开呈现 CV 和缺失数量。

    Args:
        table: 阶段为索引的质量表。
        title: 数据集与运行标识。
        path: 输出图文件。
    """
    panels = [("median_qc_cv_pct", "QC CV (%)", ".2f"),
              ("median_study_cv_pct", "Study repeat CV (%)", ".2f"),
              ("study_missing", "Missing study values", ",.0f")]
    panels = [p for p in panels if p[0] in table and table[p[0]].notna().any()]
    fig = Figure(figsize=(5 * len(panels) + 2, max(3.5, .48 * len(table) + 1.8)),
                 layout="constrained")
    axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    palette = {"normalized": "#147e78", "corrected": "#386699", "imputed": "#b45c39"}
    colors = [palette.get(k.split("/")[-1], "#8293a7") for k in table.index]
    for ax, (col, label, fmt) in zip(axes, panels):
        values = pd.to_numeric(table[col])
        bars = ax.barh(range(len(table)), values.fillna(0), color=colors, height=.66)
        labels = [format(v, fmt) if pd.notna(v) else "N/A" for v in values]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
        ax.set_yticks(range(len(table)), table.index)
        ax.set_xlim(0, max(values.max() * 1.32, 1))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(label, color="#243751")
    axes[0].invert_yaxis()
    fig.suptitle(title, weight="bold")
    fig.savefig(path, dpi=150)


def plot_pca(scores, variance, path):
    """绘制预先计算的主成分，按板号和可用分组分别着色。

    Args:
        scores: PCA 坐标与进样标签。
        variance: 前两个主成分的解释比例（百分比）。
        path: PNG 路径。
    """
    fig = Figure(figsize=(10, 4.3), layout="constrained")
    left, right = fig.subplots(1, 2, sharex=True, sharey=True)
    pts = left.scatter(scores.PC1, scores.PC2, c=pd.factorize(scores.plate)[0],
                       cmap="viridis", s=26)
    plates = scores.plate.unique()
    bar = fig.colorbar(pts, ax=left, ticks=range(len(plates)))
    bar.set_ticklabels(plates)
    left.set_title("Plate")
    field = "role" if scores.biological_group.equals(scores.role) else "biological_group"
    for label, block in scores.groupby(field):
        right.scatter(block.PC1, block.PC2, s=27, label=str(label), alpha=.85)
    right.set_title("Run role" if field == "role" else "Biological group")
    right.legend(fontsize=8)
    for ax in (left, right):
        ax.set_xlabel(f"PC1 ({variance[0]:.1f}%)")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel(f"PC2 ({variance[1]:.1f}%)")
    fig.savefig(path, dpi=150)


def plot_diff(frame, path):
    """逐对展示 log2 倍数变化与校正后的显著性。

    Args:
        frame: 已计算的各组 Welch 检验与 BH 结果。
        path: 输出图文件。
    """
    groups = frame.groupby(["reference", "comparison"])
    fig = Figure(figsize=(6, 3.5 * len(groups)), layout="constrained")
    for ax, ((ref, cmp), block) in zip(fig.subplots(len(groups), 1, squeeze=False)[:, 0], groups):
        ax.scatter(block.log2FC, -np.log10(block.fdr.clip(lower=1e-300)),
                   s=5, alpha=.55, color="#166f80")
        ax.set(title=f"{cmp} vs {ref}", xlabel="log2 fold change", ylabel="-log10 (BH FDR)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=145)
