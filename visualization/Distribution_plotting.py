"""进样丰度密度及归一化因子分布。"""
import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

from .plot_utils import panels, save_figure


def plot_distribution(data, meta, *, processed=None, nbins=50, smoothing=1,
                      cmap="viridis", figsize=(6, 4), fontsize=10, outfile=None):
    """按共同分箱绘制每个样本的平滑密度曲线。

    Args:
        data: 进样 × 特征的 log2 丰度。
        meta: 同序元数据。
        processed: 可选的处理后矩阵。
        nbins: 分箱数。
        smoothing: 高斯平滑标准差，单位为分箱，0 表示关闭。
        cmap: 按进样顺序取色的色板。
        figsize: 单个子图尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    fig, parts = panels(data, meta, processed, figsize)
    values = np.concatenate([frame.to_numpy().ravel() for _, frame in parts])
    edges = np.histogram_bin_edges(values[np.isfinite(values)], bins=nbins)
    centers = (edges[1:] + edges[:-1]) / 2
    colors = colormaps[cmap](np.linspace(0, 1, len(data)))
    for ax, frame in parts:
        for color, row in zip(colors, frame.to_numpy()):
            valid = row[np.isfinite(row)]
            if len(valid):
                density = np.histogram(valid, bins=edges, density=True)[0]
                if smoothing:
                    density = gaussian_filter1d(density, smoothing)
                ax.plot(centers, density, color=color, alpha=.65)
        ax.set(xlabel="log2 abundance", ylabel="Density")
    return save_figure(fig, outfile, "F05", fontsize=fontsize)


def plot_distribution_hist(data, *, nbins=30, transform=False, base=2, baseline=None,
                           color="#247d85", figsize=(5, 4), fontsize=10, outfile=None):
    """展示归一化因子直方图。

    Args:
        data: 归一化因子序列。
        nbins: 分箱数。
        transform: 是否取对数。
        base: 对数底数。
        baseline: 参考线横坐标。
        color: 柱颜色。
        figsize: 图片尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    values = np.asarray(data, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if transform:
        if np.any(values <= 0) or base <= 0 or base == 1:
            raise ValueError("对数变换要求正数及有效底数")
        values = np.log(values) / np.log(base)
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    ax.hist(values, bins=nbins, color=color)
    if baseline is not None:
        ax.axvline(baseline, color="black", linestyle="--")
    ax.set(xlabel=f"log{base} factor" if transform else "Normalization factor", ylabel="Count")
    return save_figure(fig, outfile, "F09", fontsize=fontsize)


def normalization_panel(density):
    """在相同坐标上展示各进样密度，跨方法固定板号颜色。"""
    methods = density.method.unique()
    plates = sorted(density.plate.unique())
    colors = dict(zip(plates, colormaps["viridis"](np.linspace(.08, .88, len(plates)))))
    fig = Figure(figsize=(3.1 * len(methods), 5.3), layout="constrained")
    axes = fig.subplots(2, len(methods), sharex=True, sharey=True, squeeze=False)
    for j, method in enumerate(methods):
        title = "Filter" if method == "Raw" else f"After {method}"
        axes[0,j].set_title(title, weight="bold", pad=9)
        subset = density[density.method == method]
        for i, (role, label) in enumerate([("calibration", "QC"), ("study", "Study")]):
            ax = axes[i,j]
            rows = subset[subset.role == role]
            n = rows.sample_id.nunique()
            for _, curve in rows.groupby("sample_id", sort=False):
                ax.plot(curve.log2_intensity, curve.density, lw=.8, color=colors[curve.plate.iloc[0]],
                        alpha=.65 if n <= 25 else .28)
            if j == 0:
                ax.set_ylabel(f"{label} (n = {n})\nDensity")
            if i == 1:
                ax.set_xlabel("log₂ protein intensity")
            ax.margins(x=.01)
            ax.grid(axis="y", color="#e4e9ec", linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0,0].set_ylim(0, density.density.max() * 1.06)
    handles = [Line2D([], [], color=c, label=str(p), lw=2) for p,c in colors.items()]
    fig.legend(handles=handles, title="Plate", loc="outside lower center", frameon=False,
               ncols=min(len(plates), 10), handlelength=1.2, columnspacing=1.25)
    return fig


def plot_normalization_comparison(matrices, meta, outfile):
    """传统阶段入口与论文报告复用同一密度计算和版式。"""
    from metrics.normalization import normalization_density

    return save_figure(normalization_panel(normalization_density(matrices, meta)), outfile, "F13")
