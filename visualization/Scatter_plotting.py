"""展示与协变量关联最强的特征。"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .plot_utils import stages, save_figure
from metrics.scoring import feature_correlations


def plot_scatter_series(data, meta, column_metadata, *, processed=None, data_type="continuous",
                        top_n=3, min_samples=3, plot_linreg=False, color="#247d85",
                        figsize=(5, 3), fontsize=10, outfile=None):
    """以原始矩阵的绝对相关系数排序，前后对照使用相同特征。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
        column_metadata: 协变量列名。
        processed: 可选的处理后矩阵。
        data_type: continuous、ordinal 或 nominal。
        top_n: 显示特征数。
        min_samples: 最少有效观测数。
        plot_linreg: 是否添加线性趋势线。
        color: 散点颜色。
        figsize: 单个子图尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    parts = stages(data, meta, processed)
    x = meta[column_metadata]
    common = data.columns.intersection(parts[-1][1].columns)
    corr = feature_correlations(data[common], x, data_type=data_type, min_samples=min_samples)
    names = corr.abs().nlargest(top_n).index
    if names.empty:
        raise ValueError("没有满足样本量和变异要求的共同特征")
    if data_type != "nominal":
        x = pd.to_numeric(x)
    fig = Figure(figsize=(figsize[0] * len(parts), figsize[1] * len(names)), layout="constrained")
    axes = fig.subplots(len(names), len(parts), squeeze=False, sharey="row")
    for row, name in zip(axes, names):
        for ax, (title, frame) in zip(row, parts):
            valid = x.notna() & frame[name].notna()
            a, b = x[valid], frame.loc[valid, name]
            ax.scatter(a.astype(str) if data_type == "nominal" else a, b, color=color, alpha=.7)
            if plot_linreg and data_type != "nominal" and a.nunique() > 1:
                ends = [a.min(), a.max()]
                ax.plot(ends, np.polyval(np.polyfit(a, b, 1), ends), color="#db7c42")
            ax.set(title=f"{title} {name}".strip(), xlabel=column_metadata, ylabel="log2 abundance")
    return save_figure(fig, outfile, "F06", column_metadata, fontsize)
