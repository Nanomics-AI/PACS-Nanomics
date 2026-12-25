"""只读插补模拟结果，用已保存的统计量生成比较表和图。"""
import argparse
import json
from pathlib import Path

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
    palette = ["#126962", "#c35426", "#43649c"]
    ticks = np.arange(len(weights))
    for ax, (key, label, unit) in zip(axes, panels):
        for j, model in enumerate(models):
            rows = table.loc[table.model.eq(model)].set_index("mnar_weight").reindex(weights)
            values, std = rows[key + "_mean"], rows[key + "_std"]
            x = ticks + (j - (len(models) - 1) / 2) * .18
            color = palette[j % len(palette)]
            ax.scatter(x, values, label=model, c=color, marker="os^"[j % 3], s=55, zorder=3)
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


def generate(source, dest=None):
    """从独立插补实验目录生成可直接引用的表格和图。

    Args:
        source: 含 errors_summary.csv 和 asw_summary.csv 的实验目录。
        dest: 报告目录，默认按数据集与运行编号保存。
    """
    source = Path(source).resolve()
    dataset = source.parents[1].name
    dest = Path(dest) if dest else Path(__file__).parent / dataset / "imputation" / source.name
    spec = json.loads((source / "simulation.json").read_text(encoding="utf8"))
    errors = pd.read_csv(source / "errors_summary.csv")
    widths = pd.read_csv(source / "asw_summary.csv")
    table = errors.loc[errors.mechanism.eq("ALL")].merge(
        widths, on=["model", "mnar_weight"], validate="one_to_one")
    tables, figures = dest / "tables", dest / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / "comparison.csv", index=False)
    errors.loc[errors.mechanism.ne("ALL")].to_csv(tables / "mechanisms.csv", index=False)
    label = f"{dataset.upper()}   /   Imputation"
    if "protein_limit" in spec:
        label += f"   /   Pilot, first {spec['protein_limit']} proteins"
    plot(table, label, figures / "comparison.png")
    notes = [f"# {label}", "", "![插补对比](figures/comparison.png)", "",
             "[总体指标](tables/comparison.csv) · [分机制误差和覆盖率](tables/mechanisms.csv)", "",
             "横轴为模拟参数，0 对应纯 MCAR，1 对应纯 MNAR。实际比例见本轮 masks/design.csv。",
             "图中 MAE 仅比较两种方法都能预测的真值位置。覆盖率分母是全部人工遮蔽位置。",
             "各点为已完成重复的均值，至少两次有效重复才显示标准差。ASW 按共同完整蛋白计算。"]
    if "protein_limit" in spec:
        notes.append("本次仅用于检查流程，不能据此判定模型优劣。")
    if table.asw_mean.isna().all():
        notes.append("生物分组未知或不满足 ASW 条件，未展示生物 ASW。")
    (dest / "summary.md").write_text("\n\n".join(notes), encoding="utf8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    print(generate(args.source, args.dest))

