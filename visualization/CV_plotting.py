"""分组展示各特征的对数正态 CV。"""
import numpy as np

from .plot_utils import panels, save_figure
from metrics.scoring import get_cv_log


def plot_cv_violin(data, meta, *, processed=None, group_columns=("role",), base=2,
                   scale_max=.99, color="#247d85", figsize=(5, 4), fontsize=10, outfile=None):
    """按组绘制特征 CV，单值组只标出中位数。

    Args:
        data: 进样 × 特征的对数丰度。
        meta: 同序元数据。
        processed: 可选的对照矩阵。
        group_columns: 元数据分组列，空序列表示所有进样一起计算。
        base: 对数底数。
        scale_max: 用各组分位数中的最大值统一纵轴，1 表示展示全部范围。
        color: 小提琴填充色。
        figsize: 单个子图尺寸。
        fontsize: 轴标签字号。
        outfile: 可选的输出路径。
    """
    if not 0 < scale_max <= 1:
        raise ValueError("纵轴分位数须在 (0, 1] 内")
    if isinstance(group_columns, str):
        group_columns = (group_columns,)
    fig, parts = panels(data, meta, processed, figsize)
    groups = meta.groupby(list(group_columns), observed=True).groups if group_columns else {"All": meta.index}
    upper = 0
    maximum = 0
    for ax, frame in parts:
        for i, indices in enumerate(groups.values()):
            values = get_cv_log(frame.loc[indices], base).dropna().to_numpy()
            values = values[np.isfinite(values)]
            if not len(values):
                ax.text(i, .5, "N/A", transform=ax.get_xaxis_transform(), ha="center")
                continue
            upper = max(upper, np.quantile(values, scale_max))
            maximum = max(maximum, values.max())
            if np.ptp(values) > 0:
                body = ax.violinplot(values, positions=[i], showextrema=False)["bodies"][0]
                body.set_facecolor(color)
            ax.scatter(i, np.median(values), color=color, marker="_", s=90)
        ax.set_xticks(range(len(groups)), list(map(str, groups)), rotation=30)
        ax.set(xlim=(-.5, len(groups) - .5), ylabel="Log-normal CV")
    limit = (upper or maximum or 1) * 1.08
    for ax, _ in parts:
        ax.set_ylim(0, limit)
    addition = ", ".join(group_columns) or "All"
    if maximum > limit:
        fig.supxlabel(f"Axis scaled to group P{scale_max * 100:g} + 8%   |   Full maximum {maximum:.2f}",
                      fontsize=fontsize)
        addition += f"。纵轴按各组 {scale_max:.1%} 分位数的最大值留出 8% 余量，完整最大值 {maximum:.3g}。"
    return save_figure(fig, outfile, "F03", addition, fontsize)
