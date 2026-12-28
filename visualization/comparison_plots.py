"""从论文分析表绘制统一配色的 QC、主成分和插补图。"""
from itertools import combinations

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

COLORS = {"Raw": "#89939D", "PACS3": "#037F79", "omicsGMF": "#D56942"}


def qc_plot(cv, tests=None, *, normalization=False):
    """将统计表中的百分数换算为比例，仅在显式提供检验表时显示显著性。"""
    if normalization:
        palette = {"Raw": COLORS["Raw"], "center-median": COLORS["omicsGMF"],
                   "center-mean": "#4775AB", "quantile": "#8866A9", "HELPs": COLORS["PACS3"]}
    else:
        cv = cv / 100
        palette = COLORS
    fig = Figure(figsize=(7.2 if normalization else 4.3, 4.1), layout="constrained")
    ax = fig.subplots()
    rng = np.random.default_rng(1)
    for i, name in enumerate(cv):
        color = palette[name]
        values = cv[name].dropna()
        ax.scatter(rng.uniform(i-.21, i+.21, len(values)), values,
                   color=color, alpha=.13, s=3, lw=0, rasterized=True)
        ax.boxplot(values, positions=[i], widths=.52, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=color + "55", edgecolor=color, linewidth=1.3),
                   whiskerprops=dict(color="#354350"), capprops=dict(color="#354350"),
                   medianprops=dict(color="#152739", linewidth=1.7))
    top = cv.max().max()
    bottom = cv.min().min()
    # 跨数量级时保留全部离群点，同时让箱体和中位数可读。
    use_log = not normalization and bottom > 0 and top > 6 * cv.median().max()
    if normalization and top > .4:
        # 分位数归一化可能产生零或近零 CV，低值用线性段保留这些点。
        ax.set_yscale("symlog", linthresh=.05, linscale=.45)
        ticks = [0, .025, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4]
        ax.set_yticks([t for t in ticks if t <= top*1.12])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_ylabel("QC coefficient of variation")
        ax.set_title("Linear to 0.05, then log", loc="right", fontsize=8, color="#586875", pad=10)
    elif use_log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=[1, 2, 5]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.minorticks_off()
        ax.set_ylabel("QC coefficient of variation (log scale)")
    else:
        ax.set_ylabel("QC coefficient of variation")
    def height(fraction):
        """在显示坐标中为检验横线预留等间距。"""
        return top * (top/bottom)**fraction if use_log else top * (1 + fraction)
    pairs = []
    if tests is not None:
        for row in tests[tests.metric == "QC CV"].itertuples():
            a, b = sorted(cv.columns.get_loc(n) for n in (row.method, row.reference))
            pairs.append((b-a, a, b, row.stars))
    for i, (_, a, b, label) in enumerate(sorted(pairs)):
        offset = .04 + .11 * i
        low, high = height(offset), height(offset+.02)
        ax.plot([a,a,b,b], [low,high,high,low], lw=.8, color="#414951")
        ax.text((a+b)/2, high, label, ha="center", va="bottom")
    ax.set(xticks=range(len(cv.columns)), xticklabels=["Filter" if m == "Raw" else m for m in cv.columns],
           xlim=(-.55, len(cv.columns)-.45), ylim=(bottom*.85 if use_log else 0, height(.04 + .11*len(pairs))))
    ax.grid(axis="y")
    title = "Normalization only" if normalization else "Shared proteins"
    ax.set_title(f"{title} (n = {len(cv):,})", loc="left", pad=10)
    if normalization and top > .4:
        ax.set_ylim(-.004, top*1.13)
    return fig


def pca_plot(points, key):
    """按方法分列，显示前三个主成分的两两投影。"""
    methods = points.method.unique()
    levels = sorted(points[key].dropna().unique())
    palette = dict(zip(levels, colormaps["Spectral"](np.linspace(.06, .94, len(levels)))))
    fig = Figure(figsize=(2.75*len(methods)+1.1, 7.35), layout="constrained")
    axes = fig.subplots(3, len(methods), squeeze=False)
    for col, method in enumerate(methods):
        group = points[points.method == method]
        for row, (i,j) in enumerate(combinations([1,2,3], 2)):
            ax = axes[row,col]
            for label, block in group.groupby(key):
                ax.scatter(block[f"PC{i}"], block[f"PC{j}"], color=palette[label], s=13, alpha=.73, lw=0)
            ax.set_xlabel(f"PC{i} ({group[f'var{i}'].iloc[0]:.1f}%)")
            ax.set_ylabel(f"PC{j} ({group[f'var{j}'].iloc[0]:.1f}%)")
            if row == 0:
                ax.set_title("Filter" if method == "Raw" else method, color=COLORS[method], weight="bold")
            ax.grid()
    handles = [Line2D([], [], marker="o", color=c, ls="", label=str(k), ms=5) for k,c in palette.items()]
    fig.legend(handles=handles, loc="outside right center", frameon=False,
               title="Plate" if key == "plate" else "Group", ncols=max(1, (len(levels)+23)//24))
    return fig


def imputation_plot(points, scores):
    """散点使用同一抽样位置，标注值为全量共同预测的逐轮均值。"""
    fig = Figure(figsize=(7.8, 5.9), layout="constrained")
    axes = fig.subplots(2, 2, height_ratios=[1.45, 1])
    scores = scores[scores.mechanism == "ALL"]
    limits = points[["truth", "PACS3", "omicsGMF"]].to_numpy()
    bounds = [limits.min()-.3, limits.max()+.3]
    for col, method in enumerate(["PACS3", "omicsGMF"]):
        ax = axes[0,col]
        for code, color, label in [(1, "#3979BC", "MCAR"), (2, "#E18449", "MNAR")]:
            part = points[points.code == code]
            ax.scatter(part.truth, part[method], s=3, alpha=.29, color=color, lw=0, label=label, rasterized=True)
        ax.plot(bounds, bounds, ls="--", color="#47515B", lw=.8)
        ax.set(xlim=bounds, ylim=bounds, xlabel="True log₂ intensity", ylabel="Imputed log₂ intensity")
        ax.set_title("Filter" if method == "Raw" else method, color=COLORS[method], weight="bold")
        data = scores[scores.method == method]
        ax.text(.04, .95, f"Mean r = {data.pearson.mean():.3f}\nMean MAE = {data.mae.mean():.3f}",
                transform=ax.transAxes, va="top")
        ax.legend(loc="lower right", markerscale=3, frameon=False)
        ax.grid()
        for bottom, metric, label in zip(axes[1], ["mae", "pearson"], ["MAE (log₂)", "Pearson r"]):
            stats = data.groupby("mnar_weight")[metric].agg(["mean","std"])
            bottom.errorbar(stats.index*100, stats["mean"], yerr=stats["std"], color=COLORS[method],
                            marker="o", ms=4, capsize=3, lw=1.3, label=method)
            bottom.set(xlabel="MNAR weight (%)", ylabel=label, xticks=stats.index*100)
            bottom.grid(axis="y")
    axes[1,0].legend(frameon=False, fontsize=8)
    return fig


def stage_cv_plot(data):
    """左侧以中位数和四分位区间展示分布，右侧保留逐步和累计降幅。"""
    if not {"raw_q25", "raw_q75", "q25", "q75"} <= set(data):
        raise ValueError("阶段 CV 表缺少四分位数，请先为本次运行重新生成 metrics")
    groups = data.group.unique()
    methods = data.method.unique()
    labels = {"normalized": "Normalized", "corrected": "Corrected", "imputed": "Imputed"}
    fig = Figure(figsize=(9.4, 3.15 * len(groups) + .45), layout="constrained")
    fig.get_layout_engine().set(hspace=.08, wspace=.04)
    axes = fig.subplots(len(groups), 2, squeeze=False, width_ratios=[1.1, 1])
    for row, group in enumerate(groups):
        line, bars = axes[row]
        subset = data[data.group == group]
        stages = list(subset.stage.unique())
        names = [labels[s] for s in stages]
        baseline = subset.raw_cv.iloc[0]
        x = np.arange(len(stages) + 1)
        for j, method in enumerate(methods):
            block = subset[subset.method == method].set_index("stage").reindex(stages)
            color = COLORS[method]
            # 两条流程在筛选后基线共用一个点，其余阶段略微错开以免误差线重叠。
            positions = x[1:] + (j - (len(methods)-1)/2)*.11
            line.plot(np.r_[0, positions], [baseline, *block.median_cv], color=color, lw=1.6)
            line.errorbar(positions, block.median_cv.to_numpy(),
                          yerr=np.array([block.median_cv-block.q25, block.q75-block.median_cv]),
                          fmt="os"[j], color=color, markersize=5, elinewidth=1.05,
                          capsize=3.5, capthick=1.05, label=method)
            shifts = [*block.step_reduction_pct, block.total_reduction_pct.iloc[-1]]
            y = x + (j - (len(methods)-1)/2)*.35
            rects = bars.barh(y, shifts, height=.28, color=color)
            bars.bar_label(rects, labels=[f"{v:+.1f}%" if abs(v) >= .05 else "0%" for v in shifts],
                           padding=4, fontsize=8)
        line.errorbar(0, baseline, yerr=[[baseline-subset.raw_q25.iloc[0]],
                                         [subset.raw_q75.iloc[0]-baseline]],
                      fmt="o", color="#65727d", markersize=5, capsize=3.5, elinewidth=1.05, zorder=4)
        title = "QC" if group == "QC" else "Study repeats"
        line.set_title(f"{title} median CV (IQR)", loc="left", pad=10)
        line.set(xticks=x, xticklabels=["Filter", *names], ylabel="Coefficient of variation")
        line.margins(x=.1, y=.2)
        line.set_ylim(bottom=max(0, line.get_ylim()[0]))
        line.grid(axis="y")
        bars.set_title("CV reduction from previous stage", loc="left", pad=10)
        bars.set(yticks=x, yticklabels=[*names, "Overall vs Filter"])
        bars.invert_yaxis()
        bars.axhline(len(stages)-.5, color="#bec8ce", lw=.8, ls="--")
        bars.axvline(0, color="#76848c", lw=.8)
        bars.margins(x=.27)
        bars.xaxis.set_visible(False)
        bars.spines[["bottom","left"]].set_visible(False)
        bars.tick_params(axis="y", length=0, pad=5)
    handles, legend = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncols=len(methods), frameon=False)
    return fig
