"""比较实测和随机打乱后的特征相关性。"""
from .plot_utils import panels, save_figure
from metrics.scoring import feature_correlations


def plot_correlation_distribution(data, meta, column_metadata, *, processed=None,
                                  data_type="continuous", seed=42, nbins=40, figsize=(6, 4),
                                  colors=("#247d85", "#cb7543"), fontsize=10, outfile=None):
    """绘制特征与协变量的相关系数分布。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
        column_metadata: 协变量列名。
        processed: 可选的处理后矩阵。
        data_type: continuous、ordinal 或 nominal。
        seed: 随机对照种子。
        nbins: 分箱数。
        figsize: 单个子图尺寸。
        colors: 实测与随机对照的颜色。
        fontsize: 字号。
        outfile: 可选的输出路径。
    """
    fig, parts = panels(data, meta, processed, figsize)
    for ax, frame in parts:
        for label, state, color in zip(("Observed", "Shuffled"), (None, seed), colors):
            values = feature_correlations(frame, meta[column_metadata], data_type=data_type, seed=state)
            if values.empty:
                raise ValueError(f"{column_metadata} 无可计算相关性的特征")
            ax.hist(values, bins=nbins, range=(-1, 1), alpha=.6, color=color, label=label)
        ax.set(xlabel=f"Correlation with {column_metadata}", ylabel="Features")
        ax.legend()
    return save_figure(fig, outfile, "F08", column_metadata, fontsize)
