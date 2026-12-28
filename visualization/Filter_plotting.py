"""按过滤原因汇总被移除的观测。"""
from matplotlib.figure import Figure

from .plot_utils import save_figure


def plot_filter_mask(mask, mask_description=None, *, mask_description_base=None,
                     color="#247d85", figsize=(6, 4), fontsize=10, outfile=None):
    """按原因编码统计过滤次数。

    Args:
        mask: 过滤原因矩阵，零和空值代表未过滤。
        mask_description: 以原因名称为索引、含 value 编码列的说明表。
        mask_description_base: 上一步说明表，用于排除已有原因。
        color: 柱颜色。
        figsize: 图片尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    counts = mask.stack().value_counts()
    counts = counts[~counts.index.isin([0, "", "0"])]
    if mask_description is not None:
        excluded = [0, 1, 99]
        if mask_description_base is not None:
            excluded.extend(mask_description_base["value"])
        codes = mask_description["value"]
        codes = codes[~codes.isin(excluded)]
        counts = codes.map(counts).fillna(0)
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    bars = ax.bar(counts.index.astype(str), counts, color=color)
    ax.bar_label(bars, fmt="%g")
    ax.tick_params(axis="x", rotation=35)
    ax.set(ylabel="Filtered observations", xlabel="Filter")
    return save_figure(fig, outfile, "F02", fontsize=fontsize)
