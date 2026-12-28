"""配对效应柱状图，显著性标记和颜色分别表示证据与方向。"""
from matplotlib.figure import Figure


LABELS = {"median_qc_cv_pct": "QC CV (pp)", "median_study_cv_pct": "Study CV (pp)",
          "asw": "Biological ASW", "plate_asw": "|Plate ASW|", "mae_common": "MAE (log2)"}


def plot_effects(tests, title):
    """按指标分面，绘制研究版相对每个对照的改进量及 BH 校正标记。

    Args:
        tests: 同数据集、同真实或模拟来源的配对检验表。
        title: 面板标题。
    """
    simulated = tests.source.iloc[0] == "simulated"
    keys = [key for key in LABELS if key in set(tests.metric)]
    fig = Figure(figsize=(4.1 * len(keys), 4.8 if simulated else 3.2), layout="constrained")
    axes = fig.subplots(1, len(keys), squeeze=False)[0]
    refs = list(tests.reference.unique())
    for ax, key in zip(axes, keys):
        rows = tests.loc[tests.metric.eq(key)]
        weights = sorted(rows.mnar_weight.unique()) if simulated else [None]
        stride = len(refs) + 1
        positions, labels = [], []
        bound = max(1e-6, rows.improvement.abs().max())
        for j, weight in enumerate(weights):
            block = rows.loc[rows.mnar_weight.eq(weight)] if simulated else rows
            for i, ref in enumerate(refs):
                row = block.loc[block.reference.eq(ref)].iloc[0]
                pos = j * stride + i
                value = row.improvement
                color = "#097467" if row.better else ("#be542c" if value < -1e-10 else "#718195")
                ax.barh(pos, value, height=.7, color=color)
                sign = 1 if value >= 0 else -1
                ax.text(value + sign * .04 * bound, pos, row.stars, va="center",
                        ha="left" if sign > 0 else "right", color=color, fontsize=9, weight="bold")
                positions.append(pos)
                labels.append(f"{weight:g}   {ref}" if simulated else ref)
        ax.set_yticks(positions, labels=labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(min(0., rows.improvement.min()) - .28 * bound, max(0., rows.improvement.max()) + .28 * bound)
        ax.axvline(0, color="#607282", lw=.8)
        ax.set_title(LABELS[key], loc="left", fontsize=11)
        ax.tick_params(axis="x", labelsize=8)
        ax.locator_params(axis="x", nbins=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
    fig.suptitle(title + "   |   PACS3 gain     + better   /   − worse", fontsize=13, color="#183b50")
    return fig
