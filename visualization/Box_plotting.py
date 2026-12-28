"""样本检出数与强度分布。"""
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .plot_utils import save_figure, stages


def plot_qa_box_int_and_number(data, meta, *, processed=None, color_by="role",
                               cmap="tab10", figsize=(8, 5), fontsize=10, outfile=None):
    """对照每个进样的有效特征数和 log2 丰度。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
        processed: 可选的对照矩阵。
        color_by: 分组列，传入 None 使用单色。
        cmap: 分类色板。
        figsize: 每个阶段的图宽和图高。
        fontsize: 轴标签字号。
        outfile: 可选的输出路径。
    """
    parts = stages(data, meta, processed)
    groups = meta[color_by].astype(str) if color_by else pd.Series("All", index=data.index)
    palette = {g: colormaps[cmap](i % colormaps[cmap].N) for i, g in enumerate(groups.unique())}
    colors = groups.map(palette).tolist()
    fig = Figure(figsize=(figsize[0] * len(parts), figsize[1]), layout="constrained")
    axes = fig.subplots(2, len(parts), squeeze=False, sharex="col", sharey="row",
                        height_ratios=[1, 2])
    x = np.arange(1, len(data) + 1)
    step = max(1, int(np.ceil(len(data) / 25)))
    for (top, bottom), (title, frame) in zip(axes.T, parts):
        top.bar(x, frame.count(axis=1), color=colors)
        top.set(title=title, ylabel="Detected features")
        boxes = bottom.boxplot([row[np.isfinite(row)] for row in frame.to_numpy()],
                               patch_artist=True, flierprops={"markersize": 1})
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
        bottom.set_xticks(x[::step], frame.index[::step], rotation=90)
        bottom.set_ylabel("log2 abundance")
    if color_by:
        axes[0, -1].legend(handles=[Patch(color=c, label=g) for g, c in palette.items()],
                           loc="upper left", bbox_to_anchor=(1, 1))
    return save_figure(fig, outfile, "F01", color_by or "All", fontsize)
