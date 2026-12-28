"""按生物组对比展示各方法的差异蛋白分布。"""
import numpy as np
from matplotlib.figure import Figure


def volcano_plot(data):
    """同一对比共享坐标轴，显著性和方向直接使用评价模块的结果。"""
    groups = list(data.groupby("method", sort=False))
    fig = Figure(figsize=(3.6 * len(groups), 3.4), layout="constrained")
    axes = fig.subplots(1, len(groups), sharex=True, sharey=True, squeeze=False)[0]
    limit = max(1.25, data.log2FC.abs().max() * 1.06)
    for ax, (method, frame) in zip(axes, groups):
        y = -np.log10(frame.fdr.clip(lower=1e-300))
        for selected, color in [(~(frame.up | frame.down), "#bac6ce"),
                                (frame.down, "#2468a2"), (frame.up, "#bb4829")]:
            ax.scatter(frame.log2FC[selected], y[selected], s=6, alpha=.7, color=color,
                       linewidths=0, rasterized=True)
        ax.axhline(-np.log10(.05), color="#566975", ls=":", lw=.85)
        for x in (-1, 1):
            ax.axvline(x, color="#566975", ls=":", lw=.85)
        ax.set(xlim=(-limit, limit), xlabel="log₂ fold change")
        ax.set_title(f"{method}\nDown {frame.down.sum():,}     Up {frame.up.sum():,}", fontsize=10)
    axes[0].set_ylabel("−log₁₀ FDR")
    fig.suptitle(f"{data.comparison.iloc[0]} vs {data.reference.iloc[0]}", fontsize=12, weight="bold")
    return fig
