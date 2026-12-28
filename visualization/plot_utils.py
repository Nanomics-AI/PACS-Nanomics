"""质量图共用的样本检查、分面和输出。"""
from pathlib import Path

from matplotlib.figure import Figure

from metrics.pca import validate
from metrics.results_log import log_figure, load_descriptions


def stages(data, meta, processed=None):
    """组织单阶段或前后对照的绘图数据。

    Args:
        data: 原始进样 × 特征矩阵。
        meta: 同序元数据。
        processed: 可选的处理后矩阵，允许筛选特征。
    """
    validate(data, meta)
    if processed is None:
        return [("", data)]
    validate(processed, meta)
    return [("Before", data), ("After", processed)]


def panels(data, meta, processed, figsize):
    """为每个阶段创建一个子图。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
        processed: 可选的对照矩阵。
        figsize: 每个子图的宽高（英寸）。
    """
    parts = stages(data, meta, processed)
    fig = Figure(figsize=(figsize[0] * len(parts), figsize[1]), layout="constrained")
    axes = fig.subplots(1, len(parts), squeeze=False, sharey=True)[0]
    for ax, (title, _) in zip(axes, parts):
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, [(ax, frame) for ax, (_, frame) in zip(axes, parts)]


def save_figure(fig, outfile, key, addition="", fontsize=10):
    """返回可继续编辑的图，指定路径时同时保存图片和图注。

    Args:
        fig: 当前图对象。
        outfile: 图片路径，留空时不写文件。
        key: 图注表中的标识符。
        addition: 本次绘图的附加说明。
        fontsize: 坐标轴字号。
    """
    for ax in fig.axes:
        ax.tick_params(labelsize=fontsize)
        ax.xaxis.label.set_size(fontsize)
        ax.yaxis.label.set_size(fontsize)
    if outfile is not None:
        path = Path(outfile)
        if not path.suffix:
            path = path.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        log_figure(load_descriptions("Figures_Caption.tsv"), key, path, addition)
    return fig
