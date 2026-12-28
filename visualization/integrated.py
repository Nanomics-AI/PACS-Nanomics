"""联合展示真实观测的校正质量和配对遮蔽实验，不重新拟合模型。"""
import base64
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib import colormaps

from data.results import analysis_root


MODELS = ("PACS", "omicsGMF")
PALETTE = ("#00776a", "#bf5629")
STAGES = {"filtered": "原始", "normalized": "归一化", "corrected": "校正", "imputed": "插补"}


def embed(fig, title):
    """将图嵌入离线报告，保留图片的文字说明。

    Args:
        fig: 已完成布局的 Matplotlib 图。
        title: 图片替代文字。
    """
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=145, bbox_inches="tight")
    data = base64.b64encode(stream.getvalue()).decode("ascii")
    return f'<img alt="{escape(title)}" src="data:image/png;base64,{data}">'


def simulation_plot(stats):
    """展示跨重复模拟的均值和标准差。

    Args:
        stats: 每个 MNAR 参数对应一行的配对汇总表。
    """
    panels = [("mae_common", "MAE  /  log2"), ("asw", "Biological ASW"), ("plate_asw", "Plate ASW")]
    panels = [(key, title) for key, title in panels if stats["PACS_" + key].notna().any()]
    fig = Figure(figsize=(11.5, 3.3), layout="constrained")
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    for ax, (metric, title) in zip(axes, panels):
        for j, model in enumerate(MODELS):
            key = model + "_" + metric
            xpos = np.arange(len(stats)) + (j - .5) * .09
            ax.errorbar(xpos, stats[key], yerr=stats[key + "_sd"].fillna(0), color=PALETTE[j],
                        lw=1.8, marker="os"[j], ms=5, capsize=3, label=model)
        ax.set_xticks(np.arange(len(stats)), [f"{w:g}" for w in stats.index])
        ax.set_xlabel("MNAR parameter")
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4ebee")
        ax.tick_params(labelsize=9)
    return embed(fig, "模拟遮蔽的共同 MAE、分组 ASW 和板号 ASW")


def pca_plot(root, result, stage, group, models=MODELS):
    """从常规流程的 PCA 得分绘制多模型面板。

    Args:
        root: 常规实验目录。
        result: 常规实验指标清单。
        stage: 对比的处理阶段。
        group: 按生物分组或板号着色。
        models: 按展示顺序排列的模型名称。
    """
    fig = Figure(figsize=(3.85 * (1 + len(models)), 3.55), layout="constrained")
    axes = fig.subplots(1, 1 + len(models))
    fields = ["filtered", *(f"{m}/{stage}" for m in models)]
    for ax, key, label in zip(axes, fields, ["Raw", *models]):
        data = pd.read_csv(analysis_root(root) / "analysis" / key / "pca.csv", dtype={"plate": str})
        ev = result["analyses"][key]["variance_pct"]
        if group == "plate":
            labels = data.plate.unique()
            labels = sorted(labels, key=int) if all(s.isdigit() for s in labels) else sorted(labels)
            codes = pd.Categorical(data.plate, categories=labels).codes
            points = ax.scatter(data.PC1, data.PC2, c=codes, cmap=colormaps["viridis"].resampled(len(labels)),
                                vmin=-.5, vmax=len(labels)-.5, s=25, edgecolors="white", linewidths=.4)
        else:
            colors = {"HC": "#00776a", "QC": "#8a99a7", "S": "#bf5629"}
            for i, (name, frame) in enumerate(data.groupby("biological_group")):
                color = colors.get(name, colormaps["tab20"](i % 20))
                ax.scatter(frame.PC1, frame.PC2, color=color, s=26, edgecolors="white",
                           linewidths=.4, label=name)
        ax.set(xlabel=f"PC1 {ev[0]:.1f}%", ylabel=f"PC2 {ev[1]:.1f}%")
        ax.set_title(label, loc="left", weight="bold", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.15)
    if group == "plate":
        bar = fig.colorbar(points, ax=list(axes), label="Plate", shrink=.85)
        bar.set_ticks(range(len(labels)), labels=labels)
        bar.ax.tick_params(labelsize=8)
    else:
        axes[-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
    return embed(fig, "原始与各方法的主成分得分")


def differential_panel(root, stage, dest):
    """对照 DYF 蛋白组间效应量与校正后显著性。

    Args:
        root: 未人工遮蔽的常规实验目录。
        stage: 归一化、校正或插补。
        dest: 保存配对蛋白表的目录。
    """
    tables = []
    fig = Figure(figsize=(11.5, 3.3), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax, key, label in zip(axes, ["filtered", *(f"{m}/{stage}" for m in MODELS)], ["Raw", *MODELS]):
        data = pd.read_csv(analysis_root(root) / "analysis" / key / "differential.csv")
        if data[["reference", "comparison"]].drop_duplicates().shape[0] != 1:
            raise ValueError("该图要求单个两组对比")
        passed = data.fdr.lt(.05)
        strong = passed & data.log2FC.abs().ge(1)
        y = -np.log10(data.fdr.clip(lower=1e-300))
        ax.scatter(data.log2FC, y, color="#bbcad2", s=4, alpha=.4, linewidths=0)
        ax.scatter(data.log2FC[strong], y[strong], c=np.where(data.log2FC[strong] > 0, "#bf5629", "#00776a"),
                   s=6, alpha=.75, linewidths=0)
        ax.axhline(-np.log10(.05), color="#566975", ls=":", lw=.8)
        for x in (-1, 1):
            ax.axvline(x, color="#566975", ls=":", lw=.8)
        ax.set_xlabel(f"log2 FC {data.comparison.iloc[0]} − {data.reference.iloc[0]}")
        ax.set_title(f"{label}   /   {int(strong.sum())} hits", loc="left", weight="bold", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        table = data.set_index(["protein", "reference", "comparison"])
        tables.append(table.add_prefix(label + "_"))
    axes[0].set_ylabel("−log10 FDR")
    combined = pd.concat(tables, axis=1)
    combined.to_csv(dest / f"differential_{stage}.csv", encoding="utf-8-sig")
    hits = [combined[m + "_fdr"].lt(.05) & combined[m + "_log2FC"].abs().ge(1) for m in MODELS]
    shared = hits[0] & hits[1]
    same = (combined.PACS_log2FC * combined.omicsGMF_log2FC > 0) & shared
    corr = combined.PACS_log2FC.corr(combined.omicsGMF_log2FC, method="spearman")
    caption = (f"共同达到双阈值 {shared.sum()} 个，其中 {same.sum()} 个方向一致。"
               f"仅 PACS 有 {sum(hits[0] & ~hits[1])} 个，仅 omicsGMF 有 {sum(hits[1] & ~hits[0])} 个。"
               f"共同可检验蛋白的 log2FC 秩相关为 {corr:.3f}。")
    return embed(fig, "两组差异分析火山图") + f"<p>{caption}</p>"
