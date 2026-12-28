"""模拟实验误差与覆盖率绘图。"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def plot(table, title, path):
    """呈现各场景的误差、覆盖率和样本结构，不对缺失指标补零。

    Args:
        table: 每种算法和 MNAR 参数对应一行的总体汇总表。
        title: 数据集及实验规模说明。
        path: PNG 文件名。
    """
    panels = [("mae_common", "MAE on shared predictions", "log2"),
              ("coverage", "Prediction coverage", "fraction"),
              ("asw", "Biological ASW", "silhouette"),
              ("plate_asw", "Plate ASW", "silhouette")]
    panels = [item for item in panels if table[item[0] + "_mean"].notna().any()]
    weights = sorted(table.mnar_weight.unique())
    models = list(table.model.unique())
    fig = Figure(figsize=(4.4 * len(panels), 4.4), layout="constrained")
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    palette = ["#126962", "#c35426", "#43649c", "#853c86"]
    ticks = np.arange(len(weights))
    for ax, (key, label, unit) in zip(axes, panels):
        for j, model in enumerate(models):
            rows = table.loc[table.model.eq(model)].set_index("mnar_weight").reindex(weights)
            values, std = rows[key + "_mean"], rows[key + "_std"]
            x = ticks + (j - (len(models) - 1) / 2) * .18
            color = palette[j % len(palette)]
            ax.scatter(x, values, label=model, c=color, marker="os^D"[j % 4], s=55, zorder=3)
            keep = std.notna()
            if keep.any():
                ax.errorbar(x[keep], values[keep], yerr=std[keep], fmt="none",
                            capsize=4, color=color, lw=1.4)
        ax.set_xticks(ticks, [f"{w:g}" for w in weights])
        ax.set_xlim(-.45, len(weights) - .55)
        ax.set_xlabel("MNAR parameter")
        ax.set_title(label, fontsize=12, color="#203851")
        if unit == "fraction":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if unit == "log2":
            ax.set_ylabel("log2 intensity")
        ax.margins(y=.2)
        ax.grid(axis="y", color="#e0e6eb")
        ax.spines[["left", "top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.2), ncol=len(models), fontsize=9)
    fig.suptitle(title, color="#213653", fontsize=14, weight="bold")
    fig.savefig(path, dpi=155)
