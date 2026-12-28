"""特征检出完整性诊断。"""
from matplotlib.colors import ListedColormap

from .plot_utils import panels, save_figure


def plot_overall_completeness(data, meta, *, processed=None, order_by=None,
                              colors=("#d6dee6", "#216b76"), figsize=(6, 5),
                              fontsize=10, outfile=None):
    """按检出率排序显示观测和缺失位置。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
        processed: 可选的处理后矩阵。
        order_by: 用于排序进样的元数据列。
        colors: 缺失色和检出色。
        figsize: 单个子图尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    fig, parts = panels(data, meta, processed, figsize)
    index = meta.sort_values(order_by, kind="stable").index if order_by else meta.index
    for ax, frame in parts:
        present = frame.loc[index].notna()
        rate = present.mean().sort_values(ascending=False, kind="stable")
        ax.imshow(present[rate.index].T, aspect="auto", interpolation="nearest",
                  cmap=ListedColormap(colors), vmin=0, vmax=1)
        for threshold in (1, .75, .5, .33):
            count = rate.ge(threshold).sum()
            if 0 < count < len(rate):
                ax.axhline(count - .5, color="white", lw=.75)
        ax.set(xlabel="Samples", ylabel="Features by detection rate")
    return save_figure(fig, outfile, "F11", fontsize=fontsize)


def plot_completeness_vs_abundance_scatter(data, meta, *, processed=None, gridsize=25,
                                           cmap="inferno", figsize=(6, 5), fontsize=10, outfile=None):
    """绘制丰度与检出率的六边形密度及边缘分布。

    Args:
        data: 进样 × 特征的 log2 丰度。
        meta: 同序元数据。
        processed: 可选的处理后矩阵。
        gridsize: 横轴网格数。
        cmap: 密度色板。
        figsize: 单个子图尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    fig, parts = panels(data, meta, processed, figsize)
    for ax, frame in parts:
        mean = frame.mean().dropna()
        if mean.empty:
            raise ValueError("没有可计算丰度的特征")
        bins = ax.hexbin(mean, frame[mean.index].notna().mean(), gridsize=gridsize,
                         cmap=cmap, mincnt=1, bins="log", marginals=True)
        fig.colorbar(bins, ax=ax, label="Features")
        ax.set(xlabel="Mean log2 abundance", ylabel="Completeness", ylim=(-.03, 1.03))
    return save_figure(fig, outfile, "F10", fontsize=fontsize)
