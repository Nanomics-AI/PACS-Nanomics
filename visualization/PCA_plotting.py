"""进样主成分分析与元数据关联图。"""
import numpy as np
import pandas as pd
from itertools import combinations
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from scipy.stats import chi2

from .plot_utils import validate, save_figure, stages


from metrics.pca import pca


def plot_pca(data, meta, *, processed=None, color_by="plate", n_components=2,
             show_ellipse=False, confidence=.95, cmap="tab10", continuous=False,
             figsize=(5, 4), fontsize=10, outfile=None, fitted=None):
    """按主成分组合绘制散点图，分类变量可添加组内置信椭圆。

    Args:
        data: 进样 × 特征的 log2 矩阵。
        meta: 同序元数据。
        processed: 可选的处理后矩阵。
        color_by: 元数据列或 Missingness、Mean_Intensities、Median_Intensities。
        n_components: 要展示的主成分数。
        show_ellipse: 是否绘制组内椭圆。
        confidence: 椭圆覆盖概率。
        cmap: 颜色映射。
        continuous: 是否对数值元数据使用连续色标。
        figsize: 单个子图尺寸。
        fontsize: 坐标轴字号。
        outfile: 可选的输出路径。
        fitted: 可复用的原始矩阵 pca 返回值。
    """
    parts = stages(data, meta, processed)
    pairs = list(combinations(range(min(n_components, len(data))), 2))
    if not pairs or not 0 < confidence < 1:
        raise ValueError("至少需要两个进样和主成分，置信水平须介于 0 与 1 之间")
    fig = Figure(figsize=(figsize[0] * len(parts), figsize[1] * len(pairs)), layout="constrained")
    axes = fig.subplots(len(pairs), len(parts), squeeze=False)
    if color_by in meta:
        labels = [meta[color_by]] * len(parts)
    else:
        continuous = True
        properties = {
            "Missingness": lambda y: y.isna().mean(axis=1),
            "Mean_Intensities": lambda y: y.mean(axis=1),
            "Median_Intensities": lambda y: y.median(axis=1),
            "Sum_Intensities": lambda y: np.log2(np.exp2(y).sum(axis=1, min_count=1)),
            "Number": lambda y: y.count(axis=1),
        }
        labels = [properties[color_by](frame) for _, frame in parts]
    if continuous:
        scale = pd.to_numeric(pd.concat(labels))
    for col, ((title, frame), label) in enumerate(zip(parts, labels)):
        scores, variance = fitted if col == 0 and fitted is not None else pca(frame, meta, n_components)
        if scores is None:
            raise ValueError("矩阵没有变异，无法绘制 PCA")
        validate(scores, meta)
        for ax, (i, j) in zip(axes[:, col], pairs):
            x, y = scores[f"PC{i+1}"], scores[f"PC{j+1}"]
            if continuous:
                points = ax.scatter(x, y, c=pd.to_numeric(label), cmap=cmap,
                                    vmin=scale.min(), vmax=scale.max())
                fig.colorbar(points, ax=ax, label=color_by)
            else:
                groups = label.astype(str)
                for k, name in enumerate(groups.unique()):
                    color = colormaps[cmap](k % colormaps[cmap].N)
                    a, b = x[groups == name], y[groups == name]
                    ax.scatter(a, b, label=name, color=color, alpha=.8)
                    if show_ellipse and len(a) >= 3:
                        values, vectors = np.linalg.eigh(np.cov(a, b))
                        radii = np.sqrt(values.clip(min=0) * chi2.ppf(confidence, 2))
                        angle = np.degrees(np.arctan2(*vectors[::-1, 0]))
                        ax.add_patch(Ellipse((a.mean(), b.mean()), *(2 * radii),
                                             angle=angle, fill=False, edgecolor=color))
                ax.legend(title=color_by, fontsize=fontsize, loc="best")
            ax.set(title=title, xlabel=f"PC{i+1} ({variance[i]:.1f}%)",
                   ylabel=f"PC{j+1} ({variance[j]:.1f}%)")
    return save_figure(fig, outfile, "F04", color_by, fontsize)


def get_vectors(metadata, data_transformed, data_columns, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, categorical_properties=None, verbose=True):
    """计算各元数据属性在前 n 个主成分上的相关向量。

    Args:
        metadata: 以进样标识为索引的元数据。
        data_transformed: 进样 × 主成分得分矩阵。
        data_columns: 得分矩阵中的进样顺序。
        n_components: 最多使用的主成分数。
        min_samples: 计算相关性的最少配对观测数。
        max_entries: 普通分类变量允许的最大水平数。
        max_entries_forced: 强制分类变量允许的最大水平数。
        min_samples_per_entry: 每个水平的最低平均样本数。
        categorical_properties: 需按分类变量处理的列名关键词。
        verbose: 是否输出编码和筛选信息。

    Returns:
        vectors: 属性 × 主成分的相关矩阵（[-1,1]）。
    """
    metadata_, data_transformed, components = get_aligned_metadata(metadata, data_transformed, data_columns, n_components)
    design = get_design_matrix(metadata_, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, categorical_properties=categorical_properties, verbose=verbose)

    vectors = pd.DataFrame(np.nan, index=design.columns, columns=components, dtype=float)
    for property_name in design.columns:
        values = design[property_name].to_numpy(dtype=float)
        for i, component in enumerate(components):
            coordinates = data_transformed[:, i]
            mask = np.isfinite(values) & np.isfinite(coordinates)
            if mask.sum() < min_samples:
                continue
            if (values[mask].std() < 1e-12) or (coordinates[mask].std() < 1e-12):
                continue
            vectors.loc[property_name, component] = float(np.corrcoef(values[mask], coordinates[mask])[0, 1])
    return vectors


def get_eta2(metadata, data_transformed, data_columns, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, min_residual_df=5, categorical_properties=None, adjusted=False, verbose=True):
    """计算各元数据属性的相关比平方（eta2）。

    eta2 是主成分被某属性解释的方差比例（即主成分对该属性各水平回归的决定系数）。
    adjusted=True 时按自由度校正，使水平数不同的属性可比。

    Args:
        metadata: 以进样标识为索引的元数据。
        data_transformed: 进样 × 主成分得分矩阵。
        data_columns: 得分矩阵中的进样顺序。
        n_components: 最多使用的主成分数。
        min_samples: 回归所需的最少配对观测数。
        max_entries: 普通分类变量允许的最大水平数。
        max_entries_forced: 强制分类变量允许的最大水平数。
        min_samples_per_entry: 每个水平的最低平均样本数。
        categorical_properties: 需按分类变量处理的列名关键词。
        verbose: 是否输出编码和筛选信息。
        adjusted: 是否按自由度校正解释率。
        min_residual_df: 校正时的最低残差自由度。

    Returns:
        eta2: 属性 × 主成分的相关比平方矩阵（[0,1]）。
    """
    metadata_, data_transformed, components = get_aligned_metadata(metadata, data_transformed, data_columns, n_components)
    design = get_design_matrix(metadata_, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, categorical_properties=categorical_properties, verbose=verbose)

    blocks = {}
    for property_name in metadata_.columns:
        levels = [entry for entry in design.columns if (entry == property_name) or str(entry).startswith("%s=" % property_name)]
        if len(levels) > 0:
            blocks[property_name] = levels

    eta2 = pd.DataFrame(np.nan, index=list(blocks.keys()), columns=components, dtype=float)
    for property_name, levels in blocks.items():
        block = design[levels].to_numpy(dtype=float)
        for i, component in enumerate(components):
            coordinates = data_transformed[:, i]
            mask = np.isfinite(coordinates) & np.all(np.isfinite(block), axis=1)
            if mask.sum() < min_samples:
                continue
            target = coordinates[mask]
            total = float(((target - target.mean()) ** 2).sum())
            if total < 1e-12:
                continue
            predictors = np.column_stack([np.ones(int(mask.sum())), block[mask, :]])
            coefficients = np.linalg.lstsq(predictors, target, rcond=None)[0]
            residual = float(((target - predictors.dot(coefficients)) ** 2).sum())
            value = 1.0 - (residual / total)
            degrees = int(np.linalg.matrix_rank(predictors)) - 1
            if adjusted and ((mask.sum() - degrees - 1) < min_residual_df):
                continue
            if adjusted:
                value = 1.0 - ((1.0 - value) * (mask.sum() - 1) / (mask.sum() - degrees - 1))
            elif not adjusted:
                value = min(max(value, 0.0), 1.0)
            eta2.loc[property_name, component] = value
    return eta2


def get_aligned_metadata(metadata, data_transformed, data_columns, n_components):
    """把元数据与变换后的数据按样本对齐。

    Args:
        metadata: 以进样标识为索引的元数据。
        data_transformed: 进样 × 主成分得分矩阵。
        data_columns: 得分矩阵中的进样顺序。
        n_components: 最多使用的主成分数。

    Returns:
        对齐后的元数据、截断到前 n 个主成分的坐标、主成分名列表。
    """
    data_columns = list(data_columns)
    data_transformed = np.asarray(data_transformed, dtype=float)
    if data_transformed.ndim != 2:
        raise ValueError("data_transformed has to be two-dimensional (Indices: Samples, data_columns: Components).")
    if data_transformed.shape[0] != len(data_columns):
        raise ValueError("data_transformed (%i samples) and data_columns (%i samples) do not match." % (data_transformed.shape[0], len(data_columns)))
    missing = [entry for entry in data_columns if entry not in metadata.index]
    if len(missing) > 0:
        raise ValueError("%i samples are not contained in the metadata, e.g. %s." % (len(missing), missing[0]))

    metadata_ = metadata.loc[data_columns]
    n_components = min(n_components, data_transformed.shape[1])
    components = ["PC_%i" % (i + 1) for i in range(n_components)]
    return metadata_, data_transformed[:, :n_components], components


def get_design_matrix(metadata, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, categorical_properties=None, verbose=False):
    """把元数据转成纯数值设计矩阵。

    数值/布尔属性原样保留，其余属性 one-hot 编码为 "Property=Level" 指示列；
    缺失值保留为 NaN（样本无标签时被排除而非计为 0）。恰好两水平的属性只编码
    一列（第二列只是镜像）。名称命中 categorical_properties 的数值属性也按类别
    one-hot（用于标签编码的类别，如批次编号）。

    Args:
        metadata: 以进样标识为索引的元数据。
        max_entries: 普通分类变量允许的最大水平数。
        max_entries_forced: 强制分类变量允许的最大水平数。
        min_samples_per_entry: 每个水平的最低平均样本数。
        categorical_properties: 需按分类变量处理的列名关键词。
        verbose: 是否输出编码和筛选信息。

    Returns:
        design: 数值化元数据矩阵。
    """
    categorical_properties = [] if categorical_properties is None else [str(entry).lower() for entry in categorical_properties]

    blocks = []
    dropped = {}
    encoded = []
    for property_name in metadata.columns:
        values = metadata[property_name]
        is_forced = any([entry in str(property_name).lower() for entry in categorical_properties])
        is_numeric = pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values)

        if is_numeric and not is_forced:
            blocks.append(values.astype(float).rename(property_name))
            continue
        if is_numeric:
            encoded.append(property_name)
            if np.all(np.mod(values.dropna().to_numpy(dtype=float), 1) == 0):
                values = values.astype("Int64")

        n_entries = values.dropna().nunique()
        n_samples = values.dropna().shape[0]
        limit = max_entries_forced if is_forced else max_entries
        if (n_entries < 2) or (n_entries > limit) or (n_entries >= len(metadata)) or (n_samples / n_entries < min_samples_per_entry):
            dropped[property_name] = n_entries
            continue

        dummies = pd.get_dummies(values, prefix=property_name, prefix_sep="=", dtype=float)
        if n_entries == 2:
            dummies = dummies.iloc[:, [1]]
        dummies.loc[values.isna(), :] = np.nan
        blocks.append(dummies)

    if verbose and (len(encoded) > 0):
        print("Encoded %i numeric properties as categories: %s" % (len(encoded), ", ".join([str(entry) for entry in encoded])))
    if verbose and (len(dropped) > 0):
        print("Dropped %i categorical properties (allowed: 2-%i levels, 2-%i for %s): %s" % (len(dropped), max_entries, max_entries_forced, "/".join(categorical_properties) if len(categorical_properties) > 0 else "none", ", ".join(["%s (%i levels)" % (key, value) for key, value in dropped.items()])))
    if len(blocks) == 0:
        raise ValueError("metadata does not contain any property that can be projected.")
    return pd.concat(blocks, axis=1)


def _metadata_plot(table, vectors, top_n, noise_level, figsize, fontsize, outfile, color):
    """按二维投影长度选出关联最强的元数据属性。

    Args:
        table: 属性 × 主成分的关联表。
        vectors: 是否绘制有方向的相关向量。
        top_n: 每个平面最多标注的属性数。
        noise_level: 属性投影长度下限。
        figsize: 每个平面的图宽和图高。
        fontsize: 标注字号。
        outfile: 可选的输出路径。
        color: 点或箭头的颜色。
    """
    pairs = list(combinations(table.columns, 2))
    if not pairs:
        raise ValueError("元数据关联图至少需要两个主成分")
    fig = Figure(figsize=(figsize[0], figsize[1] * len(pairs)), layout="constrained")
    for ax, (a, b) in zip(fig.subplots(len(pairs), 1, squeeze=False)[:, 0], pairs):
        distance = np.hypot(table[a], table[b])
        selected = distance[distance >= noise_level].nlargest(top_n)
        if vectors:
            ax.add_patch(Ellipse((0, 0), 2, 2, fill=False, edgecolor="0.7"))
        for name in selected.index:
            x, y = table.loc[name, [a, b]]
            if vectors:
                ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="->", color=color))
            else:
                ax.scatter(x, y, color=color)
            ax.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=fontsize)
        low = -1.1 if vectors else min(0, table[[a, b]].min().min())
        ax.set(xlabel=a, ylabel=b, xlim=(low, 1.1), ylim=(low, 1.1), aspect="equal")
        ax.grid(alpha=.2)
    return save_figure(fig, outfile, "F04A" if vectors else "F04B", fontsize=fontsize)


def plot_pca_metadata_vectors(scores, meta, *, top_n=5, noise_level=.3, figsize=(5, 5),
                              fontsize=10, outfile=None, color="#237678", **options):
    """绘制元数据与主成分的相关向量。

    Args:
        scores: pca 返回的进样坐标表。
        meta: 同序元数据。
        top_n: 每个平面最多标注的属性数。
        noise_level: 投影长度下限。
        figsize: 每个平面的尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
        color: 向量颜色。
        options: 传给 get_vectors 的属性筛选参数。
    """
    validate(scores, meta)
    pcs = scores.filter(regex=r"^PC[0-9]+$")
    table = get_vectors(meta, pcs, scores.index, n_components=pcs.shape[1], **options)
    return _metadata_plot(table, True, top_n, noise_level, figsize, fontsize, outfile, color)


def plot_pca_metadata_eta2(scores, meta, *, top_n=5, noise_level=.1, adjusted=True,
                           figsize=(5, 5), fontsize=10, outfile=None, color="#237678", **options):
    """绘制元数据对主成分的解释方差比例。

    Args:
        scores: pca 返回的进样坐标表。
        meta: 同序元数据。
        top_n: 每个平面最多标注的属性数。
        noise_level: 投影长度下限。
        adjusted: 是否按自由度校正。
        figsize: 每个平面的尺寸。
        fontsize: 字号。
        outfile: 可选的输出路径。
        color: 散点颜色。
        options: 传给 get_eta2 的属性筛选参数。
    """
    validate(scores, meta)
    pcs = scores.filter(regex=r"^PC[0-9]+$")
    table = get_eta2(meta, pcs, scores.index, n_components=pcs.shape[1], adjusted=adjusted, **options)
    return _metadata_plot(table, False, top_n, noise_level, figsize, fontsize, outfile, color)
