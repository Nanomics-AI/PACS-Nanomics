"""自然缺失判定与人工遮蔽诊断。"""
import pandas as pd
from matplotlib.figure import Figure

from metrics.missingness import detection_probability_curve
from .plot_utils import save_figure, validate


def plot_imputation_vs_covariate(data, meta, mask, column_metadata, *, detailed=True,
                                 figsize=(6, 4), fontsize=10, outfile=None):
    """按协变量顺序展示缺失类型计数，兼容模拟编码和自然缺失标签。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
        mask: 与矩阵同轴的掩码，空值、空字符串和零为未遮蔽位置。
        column_metadata: 数值型协变量列。
        detailed: 是否按标记分别绘制。
        figsize: 图片尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    validate(data, meta)
    validate(mask, meta)
    if not data.columns.equals(mask.columns):
        raise ValueError("掩码特征与丰度矩阵不一致")
    x = pd.to_numeric(meta[column_metadata]).sort_values()
    selected = mask.loc[x.index].replace({"": None, 0: None, "0": None})
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    if detailed:
        for code in selected.stack().unique():
            label = {1: "MCAR", 2: "MNAR"}.get(code, str(code))
            ax.plot(x, selected.eq(code).sum(axis=1), marker=".", label=label)
    ax.plot(x, selected.count(axis=1), "k--", label="Total")
    ax.set(xlabel=column_metadata, ylabel="Masked observations")
    ax.legend()
    return save_figure(fig, outfile, "F12", column_metadata, fontsize)


def plot_decision_boundary_estimation_curve(data, meta, *, method="response-binned-splines",
                                            boundary=.5, n_knots=3, detection_proportion_cap=1,
                                            plot_all_fits=False, figsize=(6, 4), fontsize=10, outfile=None):
    """使用缺失分类模块的拟合结果绘制检出概率及丰度阈值。

    Args:
        data: 进样 × 特征的 log2 丰度。
        meta: 同序元数据。
        method: detection_probability_curve 支持的拟合方法。
        boundary: 检出概率阈值。
        n_knots: 样条结点数。
        detection_proportion_cap: 封顶模型的渐进上限。
        plot_all_fits: 是否叠加其他模型供比较。
        figsize: 图片尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    validate(data, meta)
    methods = [method]
    if plot_all_fits:
        methods.extend(m for m in ("logit-linear", "logit-linear-fit", "logit-linear-splines",
                                   "logit-linear-capped", "logit-linear-biascorrected",
                                   "response-binned-splines") if m != method)
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    for fit in methods:
        cutoff, table = detection_probability_curve(data.T, method=fit, boundary=boundary,
                                                    n_knots=n_knots,
                                                    detection_proportion_cap=detection_proportion_cap)
        x = table["Avg Log2 Abundance"]
        if fit == method:
            ax.scatter(x, table["Completeness"], alpha=.2, s=12)
            ax.axvline(cutoff, color="0.4", linestyle=":")
            ax.axhline(boundary, color="0.4", linestyle=":")
        ax.plot(x, table["Completeness pred"], "-" if fit == method else "--", label=fit)
    ax.set(xlabel="Mean log2 abundance", ylabel="Completeness")
    ax.legend(fontsize=fontsize)
    return save_figure(fig, outfile, "F07", method, fontsize)
