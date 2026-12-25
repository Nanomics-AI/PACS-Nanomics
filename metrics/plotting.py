"""
质控（QA）绘图函数集合，直接搬自 prePAIReD 的 module_quality_assessment.py，
保留原算法逻辑与函数签名，仅做三点改良：

1. 去掉 prePAIReD 的编排层（module_helper、Figures_Captions.tsv、config 文件、
   tkinter 文件对话框等），本模块只保留「纯绘图」能力，由调用方自行组织输出。
2. 注释与 docstring 统一转为中文（标识符、API 名保持英文）。
3. 明确轴向约定（见下）。

【轴向约定（重要）】
prePAIReD 的绘图函数沿用其内部约定：输入矩阵 data_origin / data_processed 均为
「蛋白为行、样本为列」的 protein × sample 布局，metadata 以样本（列名）为索引。
项目里 data.read_file.read_protein 返回的 pg 正是这一布局，可直接传入；若数据
来自 data.prepare 的返回值 pgT（sample × protein，进样为行），则需先转置
data_origin = pgT.T。

元数据着色方面，prePAIReD 用 sample_type_column / sample_type 区分样本子集，
本项目等价概念是 meta 的 role 列（calibration=QC，study=研究样本）以及 plate、
biological_group 列。可按需把 meta 相应列当作 column_color / sample_type_column
传入，无需改动函数本身。

【函数清单】
- 辅助：get_CV_log / get_CV_log_array / get_indices_by_type /
  get_colors_by_metadata / get_colors_selection / get_color_values_by_property /
  get_property / set_aspect_equal / get_confidence_ellipse
- 质控图：plot_qa_box_int_and_number / plot_filter_mask / plot_CV_violin
- PCA：plot_PCA / plot_pca_metadata_vectors / plot_pca_metadata_eta2
- 分布与相关：plot_distribution / plot_scatter_series /
  plot_decision_boundary_estimation_curve / plot_correlation_distribution /
  plot_distribution_hist
- 完整度：plot_completeness_vs_abundance_scatter / plot_overall_completeness /
  plot_imputation_vs_covariate
"""

import os
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import MaxNLocator, AutoMinorLocator, FormatStrFormatter

from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, SplineTransformer

from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr, pointbiserialr, chi2


def log_legend(captions, key_figure, figure_path, addition=""):
    """把每张图的图注自动写入 Figure_log.txt。

    Args:
        captions: 以 key_figure 为索引的图注表。
        key_figure: 图标识符，用于定位对应图注。
        figure_path: 该图保存路径，图注日志写到其所在目录。
        addition: 额外描述，如选中的列或着色方式。
    """
    log = open(os.path.join(re.search(f"(.+?){key_figure}", figure_path).group(1), "Figure_log.txt"), "a")
    log.write("###FIGURE###: " + figure_path + "\n")
    log.write("###CAPTION###: " + captions.loc[key_figure]["Description"] + addition + "\n")
    log.close()


def get_CV_log(values, base=2):
    """在 log 正态分布与对数数据假设下计算变异系数（CV）。

    Args:
        values: 需要计算 CV 的数值数组。
        base: 对数变换的底。默认 2。

    Returns:
        cv: 给定数值的变异系数。
    """
    cv = np.sqrt(float(base ** (np.std(values, ddof=1) ** 2 * np.log(base)) - 1))
    return cv


def get_CV_log_array(df, base=2):
    """对整个矩阵（前体 × 样本）按行计算 log 正态假设下的 CV。

    Args:
        df: 前体 × 样本矩阵。
        base: 对数变换的底。默认 2。

    Returns:
        cv: 每行的变异系数列表。
    """
    cv = np.sqrt(np.float64(base ** (np.std(df, ddof=1, axis=1) ** 2 * np.log(base)) - 1))
    return list(cv)


def get_indices_by_type(data_origin, metadata, data_processed=None, sample_type_column=None, sample_type=None):
    """按样本类型（如 QC 样本）选取样本索引。

    Args:
        data_origin: 预处理前的数据（行=前体，列=样本）。
        metadata: 与 data_origin 列索引一致的元数据。
        data_processed: 预处理后的数据（可选）。
        sample_type_column: 区分样本类型的元数据列，None 则不区分。
        sample_type: 需要提取索引的样本类型。

    Returns:
        处理前/处理后的选中样本索引列表。
    """
    if sample_type_column:
        if not sample_type:
            raise ValueError("sample_type is not defined.")
        indices_origin = [index for index in metadata.index if metadata.loc[index, sample_type_column] == sample_type and index in data_origin.columns]
        if data_processed is not None:
            indices_processed = [index for index in metadata.index if metadata.loc[index, sample_type_column] == sample_type and index in data_processed.columns]
    else:
        indices_origin = [index for index in metadata.index if index in data_origin.columns]
        if data_processed is not None:
            indices_processed = [index for index in metadata.index if index in data_processed.columns]

    if not indices_origin:
        raise ValueError("No indices for selection in original found.")
    if data_processed is not None and not indices_processed:
        raise ValueError("No indices for selection in processed found.")

    if data_processed is not None:
        return indices_origin, indices_processed
    return indices_origin


def get_colors_by_metadata(metadata, column_color, indices_origin, indices_processed=None, column_values_origin=None, column_values_processed=None, cmap="viridis", continuous=False):
    """按元数据列给样本着色。

    Args:
        metadata: 与 data_origin 列索引一致的元数据。
        column_color: 用于着色的元数据列。
        indices_origin / indices_processed: 处理前/后选中样本索引。
        column_values_origin / column_values_processed: 每个样本的颜色值，
            None 时从 metadata.loc[indices, column_color] 取。
        cmap: 色图。默认 "viridis"。
        continuous: 是否为连续值着色。默认 False（离散）。

    Returns:
        处理前/后的 RGBA 颜色列表、颜色归一化 norm 与离散值映射 values_dict。
    """
    if column_values_origin is None:
        if column_color not in metadata.columns:
            raise ValueError("Column not found in metadata")
        column_values_origin = metadata.loc[indices_origin, column_color]
        if indices_processed is not None:
            column_values_processed = metadata.loc[indices_processed, column_color]

    if indices_processed is not None:
        colors_origin, colors_processed, norm, values_dict = get_colors_selection(column_values_origin, column_values_processed, cmap=cmap, continuous=continuous)
        return colors_origin, colors_processed, norm, values_dict
    colors_origin, norm, values_dict = get_colors_selection(column_values_origin, column_values_processed=None, cmap=cmap, continuous=continuous)
    return colors_origin, norm, values_dict


def get_colors_selection(column_values_origin, column_values_processed=None, cmap="viridis", continuous=False):
    """根据连续或离散的 pd.Series 生成颜色。

    缺失值（NaN/None）统一着灰色 (0.7, 0.7, 0.7)。

    Returns:
        处理前/后的 RGBA 颜色列表、norm 与 values_dict（仅离散时填充）。
    """
    cmap_ = plt.get_cmap(cmap)
    color_nan = (0.7, 0.7, 0.7, 1.0)

    column_values_origin = pd.Series(np.asarray(column_values_origin, dtype=object))
    if column_values_processed is not None:
        column_values_processed = pd.Series(np.asarray(column_values_processed, dtype=object))

    if continuous:
        column_values_origin = pd.to_numeric(column_values_origin, errors="coerce")
        if column_values_processed is not None:
            column_values_processed = pd.to_numeric(column_values_processed, errors="coerce")
            vmin = np.nanmin((np.nanmin(column_values_origin), np.nanmin(column_values_processed)))
            vmax = np.nanmax((np.nanmax(column_values_origin), np.nanmax(column_values_processed)))
        else:
            vmin = np.nanmin(column_values_origin)
            vmax = np.nanmax(column_values_origin)
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        values_dict = {}
    else:
        # 按首次出现的顺序取非缺失唯一值，保证混合类型与 NaN 都安全。
        values = list(pd.unique(column_values_origin.dropna()))
        if column_values_processed is not None:
            values += [value for value in pd.unique(column_values_processed.dropna()) if value not in values]
        values_dict = {value: (1 + 2 * ind) / (2 * len(values)) for ind, value in enumerate(values)}
        column_values_origin = column_values_origin.map(values_dict)
        bounds = np.linspace(0, 1, max(len(values), 1) + 1)
        norm = mpl.colors.BoundaryNorm(bounds, cmap_.N)
        if column_values_processed is not None:
            column_values_processed = column_values_processed.map(values_dict)

    colors_origin = [color_nan if pd.isna(el) else cmap_(norm(el)) for el in column_values_origin]
    if column_values_processed is not None:
        colors_processed = [color_nan if pd.isna(el) else cmap_(norm(el)) for el in column_values_processed]
        return colors_origin, colors_processed, norm, values_dict
    return colors_origin, norm, values_dict


def get_color_values_by_property(data_origin, coloring_property, data_processed=None, base=2):
    """按样本计算用于着色的属性值。

    Args:
        coloring_property: "Missingness" / "Mean_Intensities" /
            "Median_Intensities" / "Sum_Intensities"。

    Returns:
        处理前/后的属性值数组。
    """
    if coloring_property == "Missingness":
        column_values_origin = np.sum(~np.isnan(data_origin.values), axis=0)
    elif coloring_property == "Mean_Intensities":
        column_values_origin = np.nanmean(data_origin.values, axis=0)
    elif coloring_property == "Median_Intensities":
        column_values_origin = np.nanmedian(data_origin.values, axis=0)
    elif coloring_property == "Sum_Intensities":
        column_values_origin = np.log(np.nansum(base ** (data_origin.values), axis=0)) / np.log(base)
    else:
        raise ValueError(coloring_property + " for coloring type not defined")
    if data_processed is not None:
        if coloring_property == "Missingness":
            column_values_processed = np.sum(~np.isnan(data_processed.values), axis=0)
        elif coloring_property == "Mean_Intensities":
            column_values_processed = np.nanmean(data_processed.values, axis=0)
        elif coloring_property == "Median_Intensities":
            column_values_processed = np.nanmedian(data_processed.values, axis=0)
        elif coloring_property == "Sum_Intensities":
            column_values_processed = np.log(np.nansum(base ** (data_processed.values), axis=0)) / np.log(base)
        return column_values_origin, column_values_processed
    return column_values_origin


def get_property(data, indices, metadata=None, column_metadata=None, plot_by="Correlation", data_type="continuous", shuffle=False, seed=42, take_abs=False, min_samples=2):
    """为每个样本（行）计算指定属性。

    Args:
        data: 前体 × 样本矩阵。
        indices: 参与计算的样本索引。
        metadata: 与样本列一致的元数据（相关性计算时必需）。
        column_metadata: 相关性用的协变量列。
        plot_by: "Missingness" / "Mean" / "Median" / "CV" / "norm_MAE" /
            "norm_MSE" / "Correlation" / "Corr_pvalue"。
        data_type: "continuous" / "ordinal" / "nominal"。
        shuffle: 是否打乱元数据后再算相关性。
        seed: 打乱随机种子。
        take_abs: 是否取相关性的绝对值。
        min_samples: 最少有定义值的样本数。默认 2。

    Returns:
        property_peptide: 每个样本（行）的属性值 Series。
    """
    if min_samples < 2:
        min_samples = 2
    data_index = data.loc[((~data.loc[:, indices].isna()).T.sum() >= min_samples), :].index

    if plot_by == "Missingness":
        property_peptide = data.loc[data_index, indices].isna().T.sum()
    elif plot_by == "Mean":
        property_peptide = data.loc[data_index, indices].T.mean()
    elif plot_by == "Median":
        property_peptide = data.loc[data_index, indices].T.median()
    elif plot_by == "CV":
        property_peptide = pd.Series(index=data_index, data=[get_CV_log(data.loc[index, indices]) for index in data_index])
    elif plot_by == "norm_MAE":
        property_peptide = pd.Series(index=data_index, data=[mean_absolute_error(data.loc[index, indices].fillna(data.loc[index, indices].mean()), data.loc[index, indices].mean() * np.ones(len(indices))) / data.loc[index, indices].mean() for index in data_index])
    elif plot_by == "norm_MSE":
        property_peptide = pd.Series(index=data_index, data=[mean_squared_error(data.loc[index, indices].fillna(data.loc[index, indices].mean()), data.loc[index, indices].mean() * np.ones(len(indices))) / data.loc[index, indices].mean() for index in data_index])
    elif plot_by in ["Correlation", "Corr_pvalue"]:
        if metadata is None or not column_metadata:
            raise ValueError("Metadata or Metadata column is not defined.")
        masks = ~np.isnan(data.loc[data_index, indices].values)
        meta_values = metadata.loc[indices, column_metadata].to_numpy()
        metadata_values_ = [meta_values[mask] for mask in masks]
        if shuffle:
            np.random.seed(seed)
            for i, item in enumerate(metadata_values_):
                shuffled = np.array(item, copy=True)
                np.random.shuffle(shuffled)
                metadata_values_[i] = shuffled

        stats = []
        for ind, row in enumerate(data.loc[data_index, indices].values):
            mask = masks[ind]
            if data_type == "continuous":
                stats.append(pearsonr(metadata_values_[ind], row[mask]))
            elif data_type == "ordinal":
                stats.append(spearmanr(metadata_values_[ind], row[mask]))
            elif data_type == "nominal":
                stats.append(pointbiserialr(metadata_values_[ind], row[mask]))
            else:
                raise ValueError("data_type not defined.")

        if plot_by == "Correlation":
            if take_abs:
                property_peptide = pd.Series(index=data_index, data=[abs(el[0]) for el in stats])
            else:
                property_peptide = pd.Series(index=data_index, data=[el[0] for el in stats])
        elif plot_by == "Corr_pvalue":
            property_peptide = pd.Series(index=data_index, data=[-1 * np.log10(el[1]) for el in stats])
    return property_peptide


def set_aspect_equal(ax):
    """把坐标轴纵横比设为等比例。

    Args:
        ax: 需要设置的坐标轴。
    """
    x_lim = ax.get_xlim()
    y_lim = ax.get_ylim()
    aspect = abs((x_lim[1] - x_lim[0]) / (y_lim[1] - y_lim[0]))
    ax.set_aspect(aspect)
    return


def get_confidence_ellipse(x, y, confidence=0.95, **kwargs):
    """计算置信椭圆。

    Args:
        x / y: 椭圆估计用的坐标。
        confidence: 置信区间。默认 0.95。

    Returns:
        angle / width / height: 椭圆的角度、宽度与高度。
    """
    cov = np.cov(x, y)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    chi2_val = chi2.ppf(confidence, df=2)
    width = 2 * np.sqrt(eigvals[0] * chi2_val)
    height = 2 * np.sqrt(eigvals[1] * chi2_val)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    return angle, width, height


# ---------------------------------------------------------------------------
# 质控图
# ---------------------------------------------------------------------------

def plot_qa_box_int_and_number(data_origin, metadata, data_processed=None, sample_type=None, sample_type_column=None, size=(10, 10), fontsize=15, ylabel_int="# Precursors", y_label_box="log2(Precursor quantity)", x_label="Samples", step="", outfile="Intensity_distribution_boxplot.png", column_color=None, use_metadata_coloring=False, cmap=None, continuous=False):
    """绘制「每样本观测数」散点 + 「强度箱线图」两联图。

    上图是每样本测得的前体数量，下图是强度的箱线图（25/50/75% 分位，须线最多
    延伸 1.5×IQR）。若提供 data_processed，则左右并排展示处理前/后。

    Args:
        data_origin / data_processed: 处理前/后的前体 × 样本矩阵。
        metadata: 与样本列一致的元数据。
        sample_type / sample_type_column: 选定的样本类型。
        size / fontsize / ylabel_int / y_label_box / x_label / step / outfile:
            图尺寸、字号、标签与输出路径。
        column_color / use_metadata_coloring / cmap / continuous: 元数据着色。
    """
    if not cmap:
        if continuous:
            cmap = "viridis"
        else:
            cmap = "Spectral"

    fig = plt.figure(figsize=size)
    if data_processed is not None:
        gs = GridSpec(2, 2, height_ratios=[0.25, 0.75], width_ratios=[0.5, 0.5], hspace=0.05, wspace=0.05)
    else:
        gs = GridSpec(2, 1, height_ratios=[0.25, 0.75], hspace=0.05)

    ax_numbers_origin = fig.add_subplot(gs[0, 0])
    ax_boxplot_origin = fig.add_subplot(gs[1, 0])

    if data_processed is not None:
        ax_numbers_processed = fig.add_subplot(gs[0, 1])
        ax_boxplot_processed = fig.add_subplot(gs[1, 1])

    if data_processed is not None:
        indices_origin, indices_processed = get_indices_by_type(data_origin, metadata, data_processed, sample_type_column, sample_type)
    else:
        indices_origin = get_indices_by_type(data_origin, metadata, data_processed, sample_type_column, sample_type)

    if use_metadata_coloring:
        if data_processed is not None:
            colors_origin, colors_processed, norm, values_dict = get_colors_by_metadata(metadata, column_color, indices_origin, indices_processed=indices_processed, cmap=cmap, continuous=continuous)
        else:
            colors_origin, norm, values_dict = get_colors_by_metadata(metadata, column_color, indices_origin, indices_processed=None, cmap=cmap, continuous=continuous)

    y_origin = [sum(~np.isnan(data_origin[column].values)) for column in indices_origin]
    if use_metadata_coloring:
        ax_numbers_origin.scatter(np.arange(len(indices_origin)), y_origin, c=colors_origin)
    else:
        ax_numbers_origin.scatter(np.arange(len(indices_origin)), y_origin)
    ax_numbers_origin.set_xticks(np.arange(len(indices_origin)))
    ax_numbers_origin.set_xticklabels([])
    ax_numbers_origin.set_ylabel(ylabel_int, fontsize=fontsize)
    ax_numbers_origin.set_axisbelow(True)
    ax_numbers_origin.grid(axis="y")
    ax_numbers_origin.tick_params(labelsize=fontsize)

    if data_processed is not None:
        y_processed = [sum(~np.isnan(data_processed[column].values)) for column in indices_processed]
        if use_metadata_coloring:
            ax_numbers_processed.scatter(np.arange(len(indices_processed)), y_processed, c=colors_processed)
        else:
            ax_numbers_processed.scatter(np.arange(len(indices_processed)), y_processed)
        ax_numbers_processed.set_xticks(np.arange(len(indices_processed)))
        ax_numbers_processed.set_xticklabels([])
        ax_numbers_processed.set_yticklabels([])
        ax_numbers_processed.set_axisbelow(True)
        ax_numbers_processed.grid(axis="y")
        ax_numbers_processed.tick_params(labelsize=fontsize)

    if data_processed is not None:
        ax_numbers_origin.set_title("Before " + step, fontsize=fontsize)
        ax_numbers_processed.set_title("After " + step, fontsize=fontsize)

    if data_processed is not None:
        y_lim = (np.nanmin([np.nanmin(y_origin), np.nanmin(y_processed)]) * 0.95, np.nanmax([np.nanmax(y_origin), np.nanmax(y_processed)]) * 1.05)
    else:
        y_lim = (np.nanmin(y_origin) * 0.95, np.nanmax(y_origin) * 1.05)

    ax_numbers_origin.set_ylim(y_lim)
    ax_numbers_origin.set_xlim(-1, len(indices_origin))
    if data_processed is not None:
        ax_numbers_processed.set_ylim(y_lim)
        ax_numbers_processed.set_xlim(-1, len(indices_processed))

    data_origin_filtered = [data_origin[column].copy().dropna().values for column in indices_origin]
    bplot = ax_boxplot_origin.boxplot(data_origin_filtered, patch_artist=True, medianprops=dict(color="w"))
    if use_metadata_coloring:
        for patch, color in zip(bplot["boxes"], colors_origin):
            patch.set_facecolor(color)

    ax_boxplot_origin.set_ylabel(y_label_box, fontsize=fontsize)
    ax_boxplot_origin.set_xticklabels([])
    ax_boxplot_origin.set_xlabel(x_label, fontsize=fontsize)
    ax_boxplot_origin.tick_params(labelsize=fontsize)
    ax_boxplot_origin.set_axisbelow(True)
    ax_boxplot_origin.grid(axis="y")

    if data_processed is not None:
        data_processed_filtered = [data_processed[column].copy().dropna().values for column in indices_processed]
        bplot = ax_boxplot_processed.boxplot(data_processed_filtered, patch_artist=True, medianprops=dict(color="w"))
        if use_metadata_coloring:
            for patch, color in zip(bplot["boxes"], colors_processed):
                patch.set_facecolor(color)
        ax_boxplot_processed.set_xticklabels([])
        ax_boxplot_processed.set_xlabel(x_label, fontsize=fontsize)
        ax_boxplot_processed.set_yticklabels([])
        ax_boxplot_processed.tick_params(labelsize=fontsize)
        ax_boxplot_processed.set_axisbelow(True)
        ax_boxplot_processed.grid(axis="y")

    if data_processed is not None:
        y_lim = (np.min([data_processed[indices_processed].replace(-1 * np.inf, np.nan).min().min(), data_origin[indices_origin].replace(-1 * np.inf, np.nan).min().min()]) * 0.95,
                 np.max([data_processed[indices_processed].replace(+1 * np.inf, np.nan).max().max(), data_origin[indices_origin].replace(+1 * np.inf, np.nan).max().max()]) * 1.05)
    else:
        y_lim = (data_origin[indices_origin].min().min() * 0.95, data_origin[indices_origin].max().max() * 1.05)

    ax_boxplot_origin.set_ylim(y_lim)
    ax_boxplot_origin.set_xlim(0, len(indices_origin) + 1)
    if data_processed is not None:
        ax_boxplot_processed.set_ylim(y_lim)
        ax_boxplot_processed.set_xlim(0, len(indices_processed) + 1)

    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_filter_mask(mask, mask_description, mask_description_base=None, use_mask_values=False, size=(5, 5), fontsize=15, fontsize_filters=10, outfile="Mask_description_barplot.png", title="Dropouts"):
    """绘制过滤掩码的柱状图（每个过滤原因的出现次数）。

    Args:
        mask: 过滤掩码矩阵。
        mask_description: 每个过滤原因的标识表。
        mask_description_base: 上一步骤的过滤标识（用于只画新增原因）。
        use_mask_values: 是否直接从掩码取值而非描述表。
    """
    if use_mask_values:
        mask.fillna(0, inplace=True)
        mask_values = list(set(pd.melt(mask)["value"].values) ^ set([0]))
        mask_values.sort()
    else:
        description_dict = {mask_description.loc[index, "value"]: index for index in mask_description.index}
        if mask_description_base is not None:
            mask_values = [value for value in list(description_dict.keys()) if value not in [0, 1, 99] and value not in list(mask_description_base["value"].values)]
        else:
            mask_values = [value for value in list(description_dict.keys()) if value not in [0, 1, 99]]

    heigths = [(mask == value).sum().sum() for value in mask_values]

    fig, ax = plt.subplots()
    fig.set_size_inches(size)
    ax.bar(np.arange(len(mask_values)), heigths)
    ax.set_xticks(np.arange(len(mask_values)), heigths)
    if use_mask_values:
        ax.set_xticklabels(mask_values, fontsize=fontsize_filters, rotation=45, ha="right")
    else:
        ax.set_xticklabels(np.vectorize(description_dict.get)(mask_values), fontsize=fontsize_filters, rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.set_ylabel("Occurence", fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize)
    ax.set_yscale("log")
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major")
    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_CV_violin(data_origin, metadata, data_processed=None, group_columns=[], size=(1, 5), fontsize=15, fontsize_title=15, calc_widths=False, step="", outfile="CV_violinplot.png", base=2, scale_max=0.95, y_lim=None, write_to_disk=False):
    """绘制不同样本类型的 CV 小提琴图。

    Args:
        data_origin / data_processed: 处理前/后的前体 × 样本矩阵。
        metadata: 与样本列一致的元数据。
        group_columns: 区分样本类型的元数据列（也可含 "Batch" 等）。
        calc_widths: 是否按最大宽度缩放小提琴。
        y_lim: 用于遮罩离群点的 y 轴范围（仅视觉）。
        write_to_disk: 是否把 CV 存到 outfile 同名前缀的 tsv。

    Returns:
        y_lim 不为 None 时返回处理前/后是否有 CV 越界的布尔值。
    """
    if data_processed is not None:
        group_dict_comp = {str(group_column) + "__" + str(group): [index for index in metadata[metadata[group_column] == group].index if index in data_origin.columns and index in data_processed.columns] for group_column in group_columns for group in np.unique(metadata[group_column].values)}
    else:
        group_dict_comp = {str(group_column) + "__" + str(group): [index for index in metadata[metadata[group_column] == group].index if index in data_origin.columns] for group_column in group_columns for group in np.unique(metadata[group_column].values)}
    group_dict = {}

    keys = list(group_dict_comp.keys())
    for ind, key in enumerate(keys):
        for key_2 in keys[ind + 1:]:
            if key.split("__")[0] != key_2.split("__")[0]:
                group_dict.update({key + "___" + key_2: list(set(group_dict_comp[key]) & set(group_dict_comp[key_2]))})
    if not group_dict:
        group_dict = group_dict_comp
    if not group_dict:
        group_dict = {"All": list(data_origin.columns)}

    cvs_lognormal_origin = [get_CV_log_array(data_origin.loc[:, [column for column in group_dict[group] if column in data_origin.columns]], base=base) for group in group_dict.keys()]

    if write_to_disk:
        pd.DataFrame(columns=data_origin.index, index=group_dict.keys(), data=cvs_lognormal_origin).T.to_csv(outfile[:-4] + "_CVs_origin.tsv", sep="\t")

    cvs_lognormal_origin = [[el for el in item if not np.isnan(el)] for item in cvs_lognormal_origin]
    cvs_lognormal_origin = [item if item or sum(item) > 0 else [np.nan] * 2 for item in cvs_lognormal_origin]

    if data_processed is not None:
        cvs_lognormal_processed = [get_CV_log_array(data_processed.loc[:, [column for column in group_dict[group] if column in data_processed.columns]], base=base) for group in group_dict.keys()]
        if write_to_disk:
            pd.DataFrame(columns=data_processed.index, index=group_dict.keys(), data=cvs_lognormal_processed).T.to_csv(outfile[:-4] + "_CVs_processed.tsv", sep="\t")
        cvs_lognormal_processed = [[el for el in item if not np.isnan(el)] for item in cvs_lognormal_processed]
        cvs_lognormal_processed = [item if item else [np.nan] * 2 for item in cvs_lognormal_processed]

    if y_lim:
        cross_border_origin = any(True if el > y_lim[1] else False for el in [max(item) for item in cvs_lognormal_origin])
        cvs_lognormal_origin = [[el for el in item if el >= y_lim[0] and el <= y_lim[1]] for item in cvs_lognormal_origin]
        cvs_lognormal_origin = [[np.nan, np.nan] if not el else el for el in cvs_lognormal_origin]
        if data_processed is not None:
            cvs_lognormal_processed = [[el for el in item if el >= y_lim[0] and el <= y_lim[1]] for item in cvs_lognormal_processed]
            cvs_lognormal_processed = [[np.nan, np.nan] if not el else el for el in cvs_lognormal_processed]
            cross_border_processed = any(True if el > y_lim[1] else False for el in [max(item) for item in cvs_lognormal_processed])
        else:
            cross_border_processed = False

    if calc_widths:
        min_origin = np.nanmin([el for item in cvs_lognormal_origin for el in item])
        max_origin = np.nanmax([el for item in cvs_lognormal_origin for el in item])
        widths_origin = [np.nanmax(np.histogram(cvs_lognormal_origin[ind], bins=25, range=(min_origin, max_origin))[0]) for ind in range(len(cvs_lognormal_origin)) if cvs_lognormal_origin[ind]]
        if data_processed is not None:
            min_processed = np.nanmin([el for item in cvs_lognormal_processed for el in item])
            max_processed = np.nanmax([el for item in cvs_lognormal_processed for el in item])
            widths_processed = [np.nanmax(np.histogram(cvs_lognormal_processed[ind], bins=25, range=(min_processed, max_processed))[0]) for ind in range(len(cvs_lognormal_processed)) if cvs_lognormal_processed[ind]]
            scale = max(max(widths_origin), max(widths_processed))
            widths_origin = widths_origin / scale * scale_max
            widths_processed = widths_processed / scale * scale_max
        else:
            widths_origin = widths_origin / max(widths_origin) * scale_max
    else:
        widths_origin = scale_max
        widths_processed = scale_max

    size = ((size[0] * len(group_dict)) + 1, size[1])

    fig, ax = plt.subplots()
    fig.set_size_inches(size)

    bg_origin = ax.violinplot(cvs_lognormal_origin, side="low", showmedians=False, widths=widths_origin, showextrema=False)
    for pc in bg_origin["bodies"]:
        pc.set_facecolor("w")
        pc.set_edgecolor("w")
        pc.set_alpha(1)

    core_origin = ax.violinplot(cvs_lognormal_origin, side="low", showextrema=True, showmedians=True, quantiles=[[0.25, 0.75]] * len(cvs_lognormal_origin), widths=widths_origin)
    core_origin["cquantiles"].set_linestyle(":")
    core_origin["cquantiles"].set_linewidth(1)
    core_origin["cmedians"].set_linewidth(2.5)
    core_origin["cbars"].set_color("black")
    for pc in core_origin["bodies"]:
        pc.set_facecolor("royalblue")
        pc.set_edgecolor("black")
    for part in ["cmaxes", "cmins", "cquantiles", "cmedians"]:
        core_origin[part].set_color(["royalblue"] * len(cvs_lognormal_origin))

    if data_processed is not None:
        bg_processed = ax.violinplot(cvs_lognormal_processed, side="high", showmedians=False, widths=widths_processed, showextrema=False)
        for pc in bg_processed["bodies"]:
            pc.set_facecolor("w")
            pc.set_edgecolor("w")
            pc.set_alpha(1)
        core_processed = ax.violinplot(cvs_lognormal_processed, side="high", showextrema=True, showmedians=True, quantiles=[[0.25, 0.75]] * len(cvs_lognormal_processed), widths=widths_processed)
        core_processed["cquantiles"].set_linestyle(":")
        core_processed["cquantiles"].set_linewidth(1)
        core_processed["cmedians"].set_linewidth(2.5)
        core_processed["cbars"].set_color("black")
        for pc in core_processed["bodies"]:
            pc.set_facecolor("orange")
            pc.set_edgecolor("black")
        for part in ["cmaxes", "cmins", "cquantiles", "cmedians"]:
            core_processed[part].set_color(["orange"] * len(cvs_lognormal_processed))

        fig.text(0.48, 0.9, "Before " + step, ha="right", va="bottom", color="royalblue", fontsize=fontsize_title)
        fig.text(0.5, 0.9, "|", ha="center", va="bottom", fontsize=fontsize_title)
        fig.text(0.52, 0.9, "After " + step, ha="left", va="bottom", color="orange", fontsize=fontsize_title)

    ax.set_xticks(np.arange(1, len(group_dict) + 1))
    ax.set_xticklabels([item.replace("___", "\n").replace("__", ":") for item in group_dict.keys()], fontsize=fontsize, rotation=45, ha="right")
    ax.set_ylabel("Coefficient of variation", fontsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)

    if y_lim:
        ax.set_ylim(y_lim)

    ax.set_axisbelow(True)
    ax.grid(axis="y")

    plt.savefig(outfile, bbox_inches="tight")
    if y_lim:
        return cross_border_origin, cross_border_processed
    return


def plot_distribution(data_origin, metadata, data_processed=None, sample_type=None, sample_type_column=None, step="", outfile="Distribution.png", size=(10, 5), nbins=50, smoothing_factor=1e-2, fontsize=15, xlabel="log2(PQ)", cmap="Spectral"):
    """绘制每个样本的强度分布曲线（平滑后的直方图）。

    Args:
        data_origin / data_processed: 处理前/后的前体 × 样本矩阵。
        nbins: 直方图箱数。
        smoothing_factor: 样条平滑因子。
    """
    fig = plt.figure(figsize=size)
    fig.set_size_inches(size)

    if data_processed is not None:
        gs = GridSpec(1, 2, width_ratios=[0.5, 0.5], hspace=0.05, wspace=0.05)
    else:
        gs = GridSpec(1, 1, hspace=0.05)

    ax_origin = fig.add_subplot(gs[0, 0])

    if data_processed is not None:
        max_val = max(data_origin.max().max(), data_processed.max().max())
        min_val = min(data_origin.min().min(), data_processed.min().min())
    else:
        max_val = data_origin.max().max()
        min_val = data_origin.min().min()

    bin_edges = np.linspace(min_val, max_val, nbins + 1)
    width = bin_edges[1] - bin_edges[0]

    if sample_type_column:
        if not sample_type:
            raise ValueError("sample_type is not defined.")
        indices_origin = [index for index in metadata.index if metadata.loc[index, sample_type_column] == sample_type and index in data_origin.columns]
        if data_processed is not None:
            indices_processed = [index for index in metadata.index if metadata.loc[index, sample_type_column] == sample_type and index in data_processed.columns]
    else:
        indices_origin = [index for index in metadata.index if index in data_origin.columns]
        if data_processed is not None:
            indices_processed = [index for index in metadata.index if index in data_processed.columns]

    X = data_origin.loc[:, indices_origin].to_numpy()
    bin_idx = np.full(X.shape, -1, dtype=np.int64)
    valid = np.isfinite(X)
    bin_idx[valid] = ((X[valid] - min_val) / width).astype(np.int64)
    mask = (bin_idx >= 0) & (bin_idx < nbins)
    ncols = X.shape[1]
    col_idx = np.broadcast_to(np.arange(ncols), X.shape)
    flat_bins = bin_idx[mask] + col_idx[mask] * nbins
    counts = np.bincount(flat_bins, minlength=ncols * nbins).reshape(ncols, nbins)
    densities = counts / (X.shape[0] * width)
    distribution_origin = densities.tolist()

    xs = np.linspace(min_val + (max_val - min_val) / (2 * nbins), max_val - (max_val - min_val) / (2 * nbins), nbins)
    xs_fine = np.linspace(min_val + (max_val - min_val) / (2 * nbins), max_val - (max_val - min_val) / (2 * nbins), 250)

    cmap_ = plt.get_cmap(cmap)
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    color_values_origin = np.linspace(0, 1, len(indices_origin))
    colors_origin = [cmap_(norm(el)) for el in color_values_origin]

    max_y = 0
    for item, color in zip(distribution_origin, colors_origin):
        spl = UnivariateSpline(xs, item)
        spl.set_smoothing_factor(smoothing_factor)
        y_mod = spl(xs_fine)
        ax_origin.plot(xs_fine, y_mod, color=color, alpha=0.5)
        if max(y_mod) > max_y:
            max_y = max(y_mod)

    ax_origin.tick_params(labelsize=fontsize)
    ax_origin.set_xlabel(xlabel, fontsize=fontsize)
    ax_origin.set_ylabel("Density", fontsize=fontsize)
    ax_origin.grid(axis="y")
    ax_origin.set_xlim(min_val, max_val)
    ax_origin.set_ylim(0, max_y * 1.05)

    if data_processed is not None:
        ax_processed = fig.add_subplot(gs[0, 1])
        X = data_processed.loc[:, indices_processed].to_numpy()
        bin_idx = np.full(X.shape, -1, dtype=np.int64)
        valid = np.isfinite(X)
        bin_idx[valid] = ((X[valid] - min_val) / width).astype(np.int64)
        mask = (bin_idx >= 0) & (bin_idx < nbins)
        ncols = X.shape[1]
        col_idx = np.broadcast_to(np.arange(ncols), X.shape)
        flat_bins = bin_idx[mask] + col_idx[mask] * nbins
        counts = np.bincount(flat_bins, minlength=ncols * nbins).reshape(ncols, nbins)
        densities = counts / (X.shape[0] * width)
        distribution_processed = densities.tolist()

        color_values_processed = np.linspace(0, 1, len(indices_processed))
        colors_processed = [cmap_(norm(el)) for el in color_values_processed]
        for item, color in zip(distribution_processed, colors_processed):
            spl = UnivariateSpline(xs, item)
            spl.set_smoothing_factor(smoothing_factor)
            y_mod = spl(xs_fine)
            ax_processed.plot(xs_fine, y_mod, color=color, alpha=0.5)
            if max(y_mod) > max_y:
                max_y = max(y_mod)
        ax_processed.set_xlim(min_val, max_val)
        ax_processed.set_ylim(0, max_y * 1.05)

        ax_origin.set_title("Before " + step, fontsize=fontsize)
        ax_processed.set_title("After " + step, fontsize=fontsize)

        ax_processed.tick_params(labelsize=fontsize)
        ax_processed.set_xlabel(xlabel, fontsize=fontsize)
        ax_processed.set_yticklabels([])
        ax_processed.grid(axis="y")

    plt.savefig(outfile, bbox_inches="tight")
    return


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def plot_PCA(data_origin, metadata, data_processed=None, n_components=4, size=(10, 10), fontsize=15, fontsize_title=20, line_offset=0.025, fontsize_label=15, outfile="PCA.png", continuous=True, column_color=None, use_metadata_coloring=False, coloring_property="Missingness", base=2, cmap=None, plot_confidence_ellipse=False, confidence=0.95, set_axis_lim=False, axis_offset=0.1, return_fitted_data=False):
    """绘制前 n 个主成分的两两散点矩阵，支持多种着色。

    Args:
        data_origin / data_processed: 处理前/后的前体 × 样本矩阵。
        n_components: 绘制的主成分个数。
        continuous / column_color / use_metadata_coloring / coloring_property /
            cmap: 着色方式（连续/离散、元数据列、属性）。
        plot_confidence_ellipse / confidence: 是否绘制置信椭圆。
        return_fitted_data: 是否返回拟合后的主成分坐标（供后续元数据向量图用）。

    Returns:
        return_fitted_data 为 True 时返回处理前/后的主成分坐标与列名。
    """
    if not use_metadata_coloring:
        if not continuous:
            continuous = True
            print("No discrete coloring implemented without use_metadata_color==True. Used continuous=True instead.")

    if not cmap:
        if continuous:
            cmap = "viridis"
        else:
            cmap = "Spectral"

    data_origin_pca = data_origin.copy()
    if data_processed is not None:
        data_processed_pca = data_processed.copy()

    data_origin_pca[data_origin_pca == 0] = np.nan
    if data_processed is not None:
        data_processed_pca[data_processed_pca == 0] = np.nan
        if not use_metadata_coloring:
            column_values_origin, column_values_processed = get_color_values_by_property(data_origin_pca, coloring_property, data_processed_pca, base)
    elif not use_metadata_coloring:
        column_values_origin = get_color_values_by_property(data_origin, coloring_property, base=base)

    data_origin_pca.dropna(inplace=True)
    data_origin_scaled = StandardScaler().fit_transform(data_origin_pca.T)
    if use_metadata_coloring:
        column_values_origin = metadata.loc[data_origin_pca.columns, column_color].values

    pca_origin = PCA()
    data_origin_transformed = pca_origin.fit_transform(data_origin_scaled)[:, :n_components]
    var_origin = pca_origin.explained_variance_ratio_[:n_components]

    if data_processed is not None:
        data_processed_pca.dropna(inplace=True)
        data_processed_scaled = StandardScaler().fit_transform(data_processed_pca.T)
        if use_metadata_coloring:
            column_values_processed = metadata.loc[data_processed_pca.columns, column_color].values
        pca_processed = PCA()
        data_processed_transformed = pca_processed.fit_transform(data_processed_scaled)[:, :n_components]
        var_processed = pca_processed.explained_variance_ratio_[:n_components]

        colors_origin, colors_processed, norm, values_dict = get_colors_selection(column_values_origin, column_values_processed=column_values_processed, cmap=cmap, continuous=continuous)
    else:
        colors_origin, norm, values_dict = get_colors_selection(column_values_origin, column_values_processed=None, cmap=cmap, continuous=continuous)

    fig = plt.figure(figsize=(n_components * 2.5, n_components * 2.5))
    gs = GridSpec(n_components, n_components, hspace=0.1, wspace=0.1)

    for i in range(n_components - 1):
        for j in range(i + 1, n_components):
            ax = fig.add_subplot(gs[j, i])
            ax.scatter(data_origin_transformed[:, i], data_origin_transformed[:, j], alpha=0.5, c=colors_origin)

            if not continuous and plot_confidence_ellipse:
                for color in set(colors_origin):
                    group_indices = [index for index in range(len(data_origin_transformed)) if colors_origin[index] == color]
                    subset_i = data_origin_transformed[group_indices, i]
                    subset_j = data_origin_transformed[group_indices, j]
                    angle, width, height = get_confidence_ellipse(subset_i, subset_j, confidence=confidence)
                    ax.add_patch(Ellipse((np.mean(subset_i), np.mean(subset_j)), width=width, height=height, angle=angle, edgecolor=color, facecolor="None", linewidth=2))

            if set_axis_lim:
                x_min = np.min(data_origin_transformed[:, i])
                x_max = np.max(data_origin_transformed[:, i])
                x_offset = np.max((np.abs(x_min), x_max)) * (axis_offset)
                y_min = np.min(data_origin_transformed[:, j])
                y_max = np.max(data_origin_transformed[:, j])
                y_offset = np.max((np.abs(y_min), y_max)) * (axis_offset)
                ax.set_xlim(x_min - x_offset, x_max + x_offset)
                ax.set_ylim(y_min - y_offset, y_max + y_offset)

            ax.tick_params(labelsize=fontsize)
            set_aspect_equal(ax)
            if i != 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("PC " + str(j + 1) + " (" + "{:.1f}".format(var_origin[j] * 100) + "%)", fontsize=fontsize, labelpad=5)
                ax.yaxis.get_major_locator().set_params(integer=True)
            if j != n_components - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("PC " + str(i + 1) + " (" + "{:.1f}".format(var_origin[i] * 100) + "%)", fontsize=fontsize, labelpad=5)
                ax.xaxis.get_major_locator().set_params(integer=True)

            ax.set_axisbelow(True)
            ax.grid()

            if data_processed is not None:
                ax = fig.add_subplot(gs[i, j])
                ax.scatter(data_processed_transformed[:, j], data_processed_transformed[:, i], alpha=0.5, c=colors_processed)

                if not continuous and plot_confidence_ellipse:
                    for color in set(colors_origin):
                        group_indices = [index for index in range(len(data_processed_transformed)) if colors_origin[index] == color]
                        subset_i = data_processed_transformed[group_indices, i]
                        subset_j = data_processed_transformed[group_indices, j]
                        angle, width, height = get_confidence_ellipse(subset_j, subset_i, confidence=confidence)
                        ax.add_patch(Ellipse((np.mean(subset_j), np.mean(subset_i)), width=width, height=height, angle=angle, edgecolor=color, facecolor="None", linewidth=2))

                if set_axis_lim:
                    x_min = np.min(data_processed_transformed[:, j])
                    x_max = np.max(data_processed_transformed[:, j])
                    x_offset = np.max((np.abs(x_min), x_max)) * (axis_offset)
                    y_min = np.min(data_processed_transformed[:, i])
                    y_max = np.max(data_processed_transformed[:, i])
                    y_offset = np.max((np.abs(y_min), y_max)) * (axis_offset)
                    ax.set_xlim(x_min - x_offset, x_max + x_offset)
                    ax.set_ylim(y_min - y_offset, y_max + y_offset)

                ax.tick_params(labelsize=fontsize, labeltop=True, labelright=True, labelbottom=False, labelleft=False)
                set_aspect_equal(ax)
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position("right")
                ax.yaxis.get_major_locator().set_params(integer=True)
                ax.xaxis.tick_top()
                ax.xaxis.set_label_position("top")
                ax.xaxis.get_major_locator().set_params(integer=True)

                if j != n_components - 1:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel("PC " + str(i + 1) + " (" + "{:.1f}".format(var_processed[i] * 100) + "%)", fontsize=fontsize, labelpad=5)
                if i != 0:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("PC " + str(j + 1) + " (" + "{:.1f}".format(var_processed[j] * 100) + "%)", fontsize=fontsize, labelpad=5)

                ax.set_axisbelow(True)
                ax.grid()

    if data_processed is not None:
        s = 2.5 * (np.log2(n_components) + 1) / n_components
        s_min = 0.01 * n_components
        s_max = 1 - s_min
        fig.text(1.5 / (s * n_components), (s * n_components - 1.5) / (s * n_components), "Before", rotation=315, va="center", ha="right", color="royalblue", fontsize=fontsize_title)
        fig.text(1.5 / (s * n_components), (s * n_components - 1.5) / (s * n_components), "After", rotation=315, va="center", ha="left", color="orange", fontsize=fontsize_title)
        line = plt.Line2D((s_min, s_max - (.9 / n_components)), (s_max, s_min + (.9 / n_components) + (line_offset) * (n_components - 1) / n_components), color="k", linewidth=1, linestyle=":")
        fig.add_artist(line)

    cax = fig.add_subplot(gs[j, j])
    cax.set_visible(False)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=cax, aspect=10, fraction=0.8)
    cbar.ax.tick_params(labelsize=fontsize)
    if use_metadata_coloring:
        cbar.ax.set_ylabel(column_color, fontsize=fontsize_label, labelpad=10)
    else:
        if coloring_property == "Missingness":
            cbar.ax.set_ylabel("# not NaN", fontsize=fontsize_label, labelpad=10)
        elif coloring_property == "Mean_Intensities":
            cbar.ax.set_ylabel("logarithmic\nmean intensities", fontsize=fontsize_label, labelpad=10)
        elif coloring_property == "Median_Intensities":
            cbar.ax.set_ylabel("logarithmic\nmedian intensities", fontsize=fontsize_label, labelpad=10)
        elif coloring_property == "Sum_Intensities":
            cbar.ax.set_ylabel("logarithmic\nsum of intesities", fontsize=fontsize_label, labelpad=10)
    if not continuous:
        cbar.ax.set_yticks(list(values_dict.values()))
        cbar.ax.set_yticklabels(values_dict.keys())

    plt.savefig(outfile, bbox_inches="tight")
    if return_fitted_data:
        if data_processed is not None:
            return data_origin_transformed, data_processed_transformed, list(data_origin_pca.columns), list(data_processed_pca.columns)
        return data_origin_transformed, None, data_origin_pca.columns, None
    return


# ---------------------------------------------------------------------------
# PCA 元数据向量与 eta2（元数据对各主成分的贡献）
# ---------------------------------------------------------------------------

def get_vectors(metadata, data_transformed, data_columns, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, categorical_properties=None, verbose=True):
    """计算各元数据属性在前 n 个主成分上的相关向量。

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


def get_metadata_property_colors(entries, metadata, cmap="tab10"):
    """给向量表/eta2 表的每一行按元数据属性分配颜色。

    Returns:
        properties: 每个条目所属属性；labels: 条目标签；colors: 属性 → 颜色。
    """
    properties = []
    labels = []
    for entry in entries:
        name = str(entry)
        for property_name in metadata.columns:
            if (entry == property_name) or name.startswith("%s=" % property_name):
                name = str(property_name)
                break
        properties.append(name)
        labels.append(str(entry)[len(name) + 1:] if str(entry) != name else name)

    palette = plt.get_cmap(cmap)
    unique = list(dict.fromkeys(properties))
    colors = {name: palette(index % palette.N) for index, name in enumerate(unique)}
    return properties, labels, colors


def get_visible_entries(table, i, j, top_n=None, noise_level=None):
    """选取在两主成分平面内绘制的条目，按离原点距离降序。

    Args:
        table: 属性 × 主成分的坐标表。
        i / j: 绘制的两个主成分索引。
        top_n / noise_level: 只保留距离最大的 top_n 条 / 距离高于 noise_level 的条目。
    """
    x = table["PC_%i" % (i + 1)]
    y = table["PC_%i" % (j + 1)]
    distances = np.sqrt(x ** 2 + y ** 2)
    distances = distances[np.isfinite(x) & np.isfinite(y)]
    if noise_level is not None:
        distances = distances[distances >= noise_level]
    distances = distances.sort_values(ascending=False)
    if top_n is not None:
        distances = distances.iloc[:top_n]
    return list(distances.index)


def get_axis_limits(table, n_components, axis_offset=0.1):
    """为每个主成分计算共享的坐标轴范围。

    Returns:
        limits: 每个主成分的 (下界, 上界) 列表。
    """
    components = ["PC_%i" % (index + 1) for index in range(n_components)]
    values = table[components].to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    if not np.isfinite(values).any():
        return [(-0.05, 1.05) for component in components]

    lower = min(0.0, float(np.nanmin(values)))
    span = float(np.nanmax(values)) - lower
    if span < 1e-12:
        span = 1.0
    margin = span * axis_offset / 2.0
    return [(lower - margin, lower + span + margin) for component in components]


def merge_duplicate_entries(table, separator=" / ", decimals=12):
    """把坐标完全相同的属性合并成一条。

    Returns:
        merged: 每个唯一坐标组合一行的表，索引为合并后的属性名。
    """
    keys = {}
    for property_name in table.index:
        key = tuple(table.loc[property_name].round(decimals).fillna(np.inf))
        keys.setdefault(key, []).append(str(property_name))

    merged = table.loc[[names[0] for names in keys.values()]].copy()
    merged.index = [separator.join(names) for names in keys.values()]
    return merged


def get_metadata_vectors(metadata, data_origin_transformed, data_origin_columns, data_processed_transformed=None, data_processed_columns=None, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, categorical_properties=None, verbose=False):
    """计算元数据各属性在前 n 个主成分上的相关向量（处理前/后）。

    Returns:
        vectors_origin 与可选的 vectors_processed。
    """
    vectors_origin = get_vectors(metadata, data_origin_transformed, data_origin_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, categorical_properties=categorical_properties, verbose=verbose)
    if (data_processed_transformed is None) or (data_processed_columns is None):
        return vectors_origin
    vectors_processed = get_vectors(metadata, data_processed_transformed, data_processed_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, categorical_properties=categorical_properties, verbose=verbose)
    return vectors_origin, vectors_processed


def get_metadata_eta2(metadata, data_origin_transformed, data_origin_columns, data_processed_transformed=None, data_processed_columns=None, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, min_residual_df=5, categorical_properties=None, adjusted=False, verbose=False):
    """计算元数据各属性在前 n 个主成分上的 eta2（处理前/后）。

    Returns:
        eta2_origin 与可选的 eta2_processed。
    """
    eta2_origin = get_eta2(metadata, data_origin_transformed, data_origin_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, min_residual_df=min_residual_df, categorical_properties=categorical_properties, adjusted=adjusted, verbose=verbose)
    if (data_processed_transformed is None) or (data_processed_columns is None):
        return eta2_origin
    eta2_processed = get_eta2(metadata, data_processed_transformed, data_processed_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, min_residual_df=min_residual_df, categorical_properties=categorical_properties, adjusted=adjusted, verbose=verbose)
    return eta2_origin, eta2_processed


def draw_repelled_labels(ax, points, texts, label_colors, fontsize_label, padding=1.5, marker_size=6.0):
    """在锚点旁放置标签，避免与其他标签和标记重叠。

    每个标签按字符数估计尺寸，在锚点周围 8 个方向、3 档距离中选第一个空位。
    标签按给定顺序放置（最重要者优先），放远时画一条细引线。
    """
    if len(points) == 0:
        return

    origin = ax.transData.inverted().transform((0.0, 0.0))
    unit = ax.transData.inverted().transform((1.0, 1.0))
    pixel = ax.get_figure().dpi / 72.0
    per_x = abs(unit[0] - origin[0]) * pixel
    per_y = abs(unit[1] - origin[1]) * pixel

    widths = np.array([(0.55 * len(text) * fontsize_label + 2 * padding) * per_x for text in texts])
    heights = np.array([(1.15 * fontsize_label + 2 * padding) * per_y for text in texts])

    anchors = np.array(points, dtype=float)
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    marker_x = marker_size * per_x
    marker_y = marker_size * per_y

    directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    distances = [1.0, 1.8, 2.6]

    positions = np.zeros_like(anchors)
    scales = np.ones(len(anchors))
    for index in range(len(anchors)):
        best_position = None
        best_cost = None
        best_distance = 1.0
        for distance in distances:
            for direction_x, direction_y in directions:
                position = np.array([anchors[index, 0] + direction_x * (widths[index] / 2.0 + marker_x) * distance,
                                     anchors[index, 1] + direction_y * (heights[index] / 2.0 + marker_y) * distance])
                cost = 0.0
                cost += max(0.0, (x_min + widths[index] / 2.0) - position[0]) + max(0.0, position[0] - (x_max - widths[index] / 2.0))
                cost += max(0.0, (y_min + heights[index] / 2.0) - position[1]) + max(0.0, position[1] - (y_max - heights[index] / 2.0))
                cost = cost * 1000.0
                for other in range(index):
                    overlap_x = (widths[index] + widths[other]) / 2.0 - abs(position[0] - positions[other, 0])
                    overlap_y = (heights[index] + heights[other]) / 2.0 - abs(position[1] - positions[other, 1])
                    if (overlap_x > 0) and (overlap_y > 0):
                        cost += overlap_x * overlap_y / (widths[index] * heights[index])
                for other in range(len(anchors)):
                    overlap_x = widths[index] / 2.0 + marker_x - abs(position[0] - anchors[other, 0])
                    overlap_y = heights[index] / 2.0 + marker_y - abs(position[1] - anchors[other, 1])
                    if (overlap_x > 0) and (overlap_y > 0):
                        cost += overlap_x * overlap_y / (widths[index] * heights[index])
                if (best_cost is None) or (cost < best_cost):
                    best_cost = cost
                    best_position = position
                    best_distance = distance
            if best_cost < 1e-9:
                break
        positions[index] = best_position
        scales[index] = best_distance

    for index, text in enumerate(texts):
        if scales[index] > 1.0:
            ax.plot([anchors[index, 0], positions[index, 0]], [anchors[index, 1], positions[index, 1]], color=label_colors[index], linewidth=0.5, alpha=0.6, zorder=2)
        ax.text(positions[index, 0], positions[index, 1], text, color=label_colors[index], fontsize=fontsize_label, ha="center", va="center", zorder=4)
    return


def draw_vectors(ax, vectors, metadata, i, j, fontsize_label, top_n=None, noise_level=None):
    """把两个主成分的相关圆画进单个坐标轴。

    Returns:
        entries: 已绘制的条目列表。
    """
    properties, labels, colors = get_metadata_property_colors(vectors.index, metadata)
    entries = get_visible_entries(vectors, i, j, top_n=top_n, noise_level=noise_level)

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks([-0.5, 0.5], minor=True)
    ax.set_yticks([-0.5, 0.5], minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(True, alpha=0.5, which="minor", color=plt.rcParams["grid.color"], linestyle=plt.rcParams["grid.linestyle"], linewidth=plt.rcParams["grid.linewidth"])
    ax.set_aspect("equal")

    ax.add_patch(plt.Circle((0, 0), 1, edgecolor="k", facecolor="None", linewidth=1))
    ax.axhline(0, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linewidth=0.5)

    points = []
    texts = []
    label_colors = []
    for entry in entries:
        index = list(vectors.index).index(entry)
        property_name = properties[index]
        label = labels[index]
        x = vectors.loc[entry, "PC_%i" % (i + 1)]
        y = vectors.loc[entry, "PC_%i" % (j + 1)]
        ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colors[property_name], linewidth=1.5, shrinkA=0, shrinkB=0))
        points.append((x, y))
        texts.append(property_name if label == property_name else "%s : %s" % (property_name, label))
        label_colors.append(colors[property_name])

    draw_repelled_labels(ax, points, texts, label_colors, fontsize_label)
    return entries


def draw_eta2(ax, eta2, metadata, i, j, fontsize_label, top_n=None, noise_level=None, lower=0.0, limits=None):
    """把两个主成分的「关系方」画进单个坐标轴。

    Returns:
        entries: 已绘制的条目列表。
    """
    properties, labels, colors = get_metadata_property_colors(eta2.index, metadata)
    entries = get_visible_entries(eta2, i, j, top_n=top_n, noise_level=noise_level)

    if limits is None:
        ax.set_xlim(lower - 0.05, 1.05)
        ax.set_ylim(lower - 0.05, 1.05)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticks([0.5], minor=True)
        ax.set_yticks([0.5], minor=True)
    else:
        ax.set_xlim(limits[i])
        ax.set_ylim(limits[j])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="minor", length=0)
    ax.grid(True, alpha=0.5, which="minor", color=plt.rcParams["grid.color"], linestyle=plt.rcParams["grid.linestyle"], linewidth=plt.rcParams["grid.linewidth"])
    ax.set_aspect("equal")

    points = []
    texts = []
    label_colors = []
    for entry in entries:
        index = list(eta2.index).index(entry)
        property_name = properties[index]
        label = labels[index]
        x = eta2.loc[entry, "PC_%i" % (i + 1)]
        y = eta2.loc[entry, "PC_%i" % (j + 1)]
        ax.scatter(x, y, color=colors[property_name], s=60, zorder=3)
        points.append((x, y))
        texts.append(property_name if label == property_name else "%s : %s" % (property_name, label))
        label_colors.append(colors[property_name])

    draw_repelled_labels(ax, points, texts, label_colors, fontsize_label)
    return entries


def plot_pca_metadata_vectors(metadata, data_origin_transformed, data_origin_columns, data_processed_transformed=None, data_processed_columns=None, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, categorical_properties=None, verbose=False, top_n=None, noise_level=None, size=(10, 10), fontsize=15, fontsize_title=20, line_offset=0.025, fontsize_label=12, outfile="PCA_metadata_vectors.png"):
    """绘制各元数据属性对前 n 个主成分贡献的相关向量图。

    每个属性（或 one-hot 后的每个水平）在相关圆里画成一条从原点出发的向量，
    长度反映该属性在对应主成分上的相关强度。
    """
    vectors_origin = get_metadata_vectors(metadata, data_origin_transformed, data_origin_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, categorical_properties=categorical_properties, verbose=verbose)
    vectors_processed = None
    if (data_processed_transformed is not None) and (data_processed_columns is not None):
        vectors_processed = get_metadata_vectors(metadata, data_processed_transformed, data_processed_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, categorical_properties=categorical_properties, verbose=verbose)

    n_components = min(n_components, vectors_origin.shape[1])
    visible = []

    fig = plt.figure(figsize=(n_components * 2.5, n_components * 2.5))
    gs = GridSpec(n_components, n_components, hspace=0.1, wspace=0.1)

    for i in range(n_components - 1):
        for j in range(i + 1, n_components):
            ax = fig.add_subplot(gs[j, i])
            entries = draw_vectors(ax, vectors_origin, metadata, i, j, fontsize_label, top_n=top_n, noise_level=noise_level)
            visible += [entry for entry in entries if entry not in visible]

            ax.tick_params(labelsize=fontsize)
            if i != 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("PC " + str(j + 1), fontsize=fontsize, labelpad=5)
            if j != n_components - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("PC " + str(i + 1), fontsize=fontsize, labelpad=5)

            ax.set_axisbelow(True)
            ax.grid(alpha=0.5)

            if vectors_processed is not None:
                ax = fig.add_subplot(gs[i, j])
                entries = draw_vectors(ax, vectors_processed, metadata, j, i, fontsize_label, top_n=top_n, noise_level=noise_level)
                visible += [entry for entry in entries if entry not in visible]

                ax.tick_params(labelsize=fontsize, labeltop=True, labelright=True, labelbottom=False, labelleft=False)
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position("right")
                ax.xaxis.tick_top()
                ax.xaxis.set_label_position("top")

                if j != n_components - 1:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel("PC " + str(i + 1), fontsize=fontsize, labelpad=5)
                if i != 0:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("PC " + str(j + 1), fontsize=fontsize, labelpad=5)

                ax.set_axisbelow(True)
                ax.grid(alpha=0.5)

    if vectors_processed is not None:
        s = 2.5 * (np.log2(n_components) + 1) / n_components
        s_min = 0.01 * n_components
        s_max = 1 - s_min
        fig.text(1.5 / (s * n_components), (s * n_components - 1.5) / (s * n_components), "Before", rotation=315, va="center", ha="right", color="royalblue", fontsize=fontsize_title)
        fig.text(1.5 / (s * n_components), (s * n_components - 1.5) / (s * n_components), "After", rotation=315, va="center", ha="left", color="orange", fontsize=fontsize_title)
        line = plt.Line2D((s_min, s_max - (.9 / n_components)), (s_max, s_min + (.9 / n_components) + (line_offset) * (n_components - 1) / n_components), color="k", linewidth=1, linestyle=":")
        fig.add_artist(line)

    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_pca_metadata_eta2(metadata, data_origin_transformed, data_origin_columns, data_processed_transformed=None, data_processed_columns=None, n_components=4, min_samples=3, max_entries=10, max_entries_forced=30, min_samples_per_entry=5, min_residual_df=5, categorical_properties=None, adjusted=False, verbose=False, top_n=None, noise_level=None, merge_duplicates=False, set_axis_lim=False, axis_offset=0.1, size=(10, 10), fontsize=15, fontsize_title=20, line_offset=0.025, fontsize_label=12, outfile="PCA_metadata_eta2.png"):
    """绘制各元数据属性对前 n 个主成分贡献的 eta2「关系方」图。

    每个属性是单位方块内的一个点，离原点距离反映该属性解释的方差比例。
    """
    eta2_origin = get_metadata_eta2(metadata, data_origin_transformed, data_origin_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, min_residual_df=min_residual_df, categorical_properties=categorical_properties, adjusted=adjusted, verbose=verbose)
    eta2_processed = None
    if (data_processed_transformed is not None) and (data_processed_columns is not None):
        eta2_processed = get_metadata_eta2(metadata, data_processed_transformed, data_processed_columns, n_components=n_components, min_samples=min_samples, max_entries=max_entries, max_entries_forced=max_entries_forced, min_samples_per_entry=min_samples_per_entry, min_residual_df=min_residual_df, categorical_properties=categorical_properties, adjusted=adjusted, verbose=verbose)

    if merge_duplicates:
        eta2_origin = merge_duplicate_entries(eta2_origin)
        if eta2_processed is not None:
            eta2_processed = merge_duplicate_entries(eta2_processed)

    # 隐藏负值（其距离为正值会掩盖真实效应）。
    eta2_origin = eta2_origin.clip(lower=-0.05)
    if eta2_processed is not None:
        eta2_processed = eta2_processed.clip(lower=-0.05)

    n_components = min(n_components, eta2_origin.shape[1])
    lower = min(0.0, float(np.nanmin(eta2_origin.to_numpy())) if eta2_origin.notna().any().any() else 0.0)
    limits_origin = get_axis_limits(eta2_origin, n_components, axis_offset=axis_offset) if set_axis_lim else None
    limits_processed = None
    if eta2_processed is not None:
        limits_processed = get_axis_limits(eta2_processed, n_components, axis_offset=axis_offset) if set_axis_lim else None

    fig = plt.figure(figsize=(n_components * 2.5, n_components * 2.5))
    gs = GridSpec(n_components, n_components, hspace=0.1, wspace=0.1)

    for i in range(n_components - 1):
        for j in range(i + 1, n_components):
            ax = fig.add_subplot(gs[j, i])
            draw_eta2(ax, eta2_origin, metadata, i, j, fontsize_label, top_n=top_n, noise_level=noise_level, lower=lower, limits=limits_origin)

            ax.tick_params(labelsize=fontsize)
            if i != 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("PC " + str(j + 1), fontsize=fontsize, labelpad=5)
            if j != n_components - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("PC " + str(i + 1), fontsize=fontsize, labelpad=5)

            ax.set_axisbelow(True)
            ax.grid(alpha=0.5)

            if eta2_processed is not None:
                ax = fig.add_subplot(gs[i, j])
                draw_eta2(ax, eta2_processed, metadata, j, i, fontsize_label, top_n=top_n, noise_level=noise_level, lower=lower, limits=limits_processed)

                ax.tick_params(labelsize=fontsize, labeltop=True, labelright=True, labelbottom=False, labelleft=False)
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position("right")
                ax.xaxis.tick_top()
                ax.xaxis.set_label_position("top")

                if j != n_components - 1:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel("PC " + str(i + 1), fontsize=fontsize, labelpad=5)
                if i != 0:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("PC " + str(j + 1), fontsize=fontsize, labelpad=5)

                ax.set_axisbelow(True)
                ax.grid(alpha=0.5)

    if eta2_processed is not None:
        s = 2.5 * (np.log2(n_components) + 1) / n_components
        s_min = 0.01 * n_components
        s_max = 1 - s_min
        fig.text(1.5 / (s * n_components), (s * n_components - 1.5) / (s * n_components), "Before", rotation=315, va="center", ha="right", color="royalblue", fontsize=fontsize_title)
        fig.text(1.5 / (s * n_components), (s * n_components - 1.5) / (s * n_components), "After", rotation=315, va="center", ha="left", color="orange", fontsize=fontsize_title)
        line = plt.Line2D((s_min, s_max - (.9 / n_components)), (s_max, s_min + (.9 / n_components) + (line_offset) * (n_components - 1) / n_components), color="k", linewidth=1, linestyle=":")
        fig.add_artist(line)

    plt.savefig(outfile, bbox_inches="tight")
    return


# ---------------------------------------------------------------------------
# 散点、决策边界、相关分布
# ---------------------------------------------------------------------------

def plot_scatter_series(data_origin, metadata, column_metadata, data_processed=None, sample_type=None, sample_type_column=None, plot_by="Correlation", outfile="Scatter_series.png", data_type="continuous", top_n=3, size=(5, 3), ylabel="log2(Prec. Abundance)", fontsize=15, use_metadata_coloring=False, cmap=None, continuous=False, column_color=None, plot_linreg=False, base=2, step="", min_samples=10, limit_y_label=None):
    """绘制强度随协变量变化的散点序列（plot_by 属性前 top_n 个前体）。

    Args:
        column_metadata: 协变量所在的元数据列。
        plot_by: 用于选前体的属性，见 get_property。
        top_n: 绘制前 top_n 个前体。
        plot_linreg: 是否叠加线性回归。
    """
    if column_metadata:
        try:
            metadata[column_metadata] = pd.to_numeric(metadata[column_metadata])
        except Exception:
            raise TypeError("Meta data column needs to be numeric.")
    else:
        metadata = metadata.copy()
        column_metadata = "Order"
        metadata[column_metadata] = np.arange(0, metadata.shape[0])

    try:
        metadata[column_metadata] = pd.to_numeric(metadata[column_metadata])
    except Exception:
        raise TypeError("Meta data column needs to be numeric.")

    if data_processed is not None:
        indices_origin, indices_processed = get_indices_by_type(data_origin, metadata, data_processed, sample_type_column, sample_type)
    else:
        indices_origin = get_indices_by_type(data_origin, metadata, data_processed, sample_type_column, sample_type)

    property_peptide = get_property(data_origin, indices_origin, metadata, column_metadata=column_metadata, plot_by=plot_by, data_type=data_type, take_abs=True, min_samples=min_samples)
    selection = property_peptide.sort_values(ascending=False).index[:top_n]

    if data_processed is not None:
        size = (size[0] * 2, (size[1] * top_n) + 1)
    else:
        size = (size[0], (size[1] * top_n) + 1)

    if not cmap:
        if continuous:
            cmap = "viridis"
        else:
            cmap = "Spectral"

    if use_metadata_coloring:
        if data_processed is not None:
            colors_origin, colors_processed, norm, values_dict = get_colors_by_metadata(metadata, column_color, indices_origin, indices_processed=indices_processed, cmap=cmap, continuous=continuous)
        else:
            colors_origin, norm, values_dict = get_colors_by_metadata(metadata, column_color, indices_origin, indices_processed=None, cmap=cmap, continuous=continuous)

    fig = plt.figure(figsize=size)
    if data_processed is not None:
        gs = GridSpec(top_n, 2, width_ratios=[0.5, 0.5], wspace=0.05, hspace=0.05)
    else:
        gs = GridSpec(top_n, 1, hspace=0.05)

    x_lim = (np.nanmin(metadata[column_metadata].values), np.nanmax(metadata[column_metadata].values))

    for ind, el in enumerate(selection):
        if data_processed is not None:
            y_lim = (np.min([np.min(data_origin.loc[el, indices_origin]), np.min(data_processed.loc[el, indices_processed])]) * 0.98,
                     np.max([np.max(data_origin.loc[el, indices_origin]), np.max(data_processed.loc[el, indices_processed])]) * 1.02)
        else:
            y_lim = (np.min(data_origin.loc[el, indices_origin]) * 0.98, np.max(data_origin.loc[el, indices_origin]) * 1.02)

        ax_scatter_origin = fig.add_subplot(gs[ind, 0])
        if use_metadata_coloring:
            ax_scatter_origin.scatter(metadata.loc[indices_origin, column_metadata], data_origin.loc[el, indices_origin], c=colors_origin)
        else:
            ax_scatter_origin.scatter(metadata.loc[indices_origin, column_metadata], data_origin.loc[el, indices_origin])

        if not ind == top_n - 1:
            ax_scatter_origin.set_xticklabels([])
        else:
            ax_scatter_origin.set_xlabel(column_metadata, fontsize=fontsize)
        ax_scatter_origin.set_xlim(x_lim)
        ax_scatter_origin.set_ylim(y_lim)
        ax_scatter_origin.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        if limit_y_label:
            if len(el) > limit_y_label:
                el_ = el[:limit_y_label] + "..."
            else:
                el_ = el
        else:
            el_ = el
        ax_scatter_origin.set_ylabel(ylabel + "\n" + el_, fontsize=fontsize)
        ax_scatter_origin.set_axisbelow(True)
        ax_scatter_origin.grid(axis="y")
        ax_scatter_origin.tick_params(labelsize=fontsize)

        if plot_linreg:
            if use_metadata_coloring:
                for value in metadata.loc[indices_origin, column_color].dropna().unique():
                    indices_origin_nonan = [index for index in indices_origin if not np.isnan(metadata.loc[index, column_metadata]) and not np.isnan(data_origin.loc[el, index]) and metadata.loc[index, column_color] == value]
                    if len(indices_origin_nonan) < 2 or metadata.loc[indices_origin_nonan, column_metadata].nunique() < 2:
                        continue
                    x = [np.min(metadata.loc[indices_origin_nonan, column_metadata]), np.max(metadata.loc[indices_origin_nonan, column_metadata])]
                    coef = np.polyfit(metadata.loc[indices_origin_nonan, column_metadata], data_origin.loc[el, indices_origin_nonan], 1)
                    linreg = np.poly1d(coef)
                    ax_scatter_origin.plot(x, linreg(x), c="k")
            else:
                indices_origin_nonan = [index for index in indices_origin if not np.isnan(metadata.loc[index, column_metadata]) and not np.isnan(data_origin.loc[el, index])]
                x = x_lim
                coef = np.polyfit(metadata.loc[indices_origin_nonan, column_metadata], data_origin.loc[el, indices_origin_nonan], 1)
                linreg = np.poly1d(coef)
                ax_scatter_origin.plot(x, linreg(x), c="k")

        if data_processed is not None:
            ax_scatter_processed = fig.add_subplot(gs[ind, 1])
            if use_metadata_coloring:
                ax_scatter_processed.scatter(metadata.loc[indices_processed, column_metadata], data_processed.loc[el, indices_processed], c=colors_processed)
            else:
                ax_scatter_processed.scatter(metadata.loc[indices_processed, column_metadata], data_processed.loc[el, indices_processed])

            if not ind == top_n - 1:
                ax_scatter_processed.set_xticklabels([])
            else:
                ax_scatter_processed.set_xlabel(column_metadata, fontsize=fontsize)
            ax_scatter_processed.set_xlim(x_lim)
            ax_scatter_processed.set_ylim(y_lim)
            ax_scatter_processed.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax_scatter_processed.set_yticklabels([])
            ax_scatter_processed.yaxis.tick_right()
            ax_scatter_processed.set_axisbelow(True)
            ax_scatter_processed.grid(axis="y")
            ax_scatter_processed.tick_params(labelsize=fontsize)

            if ind == 0:
                ax_scatter_origin.set_title("Before " + step, fontsize=fontsize)
                ax_scatter_processed.set_title("After " + step, fontsize=fontsize)

            if plot_linreg:
                if use_metadata_coloring:
                    for value in metadata.loc[indices_processed, column_color].dropna().unique():
                        indices_processed_nonan = [index for index in indices_processed if not np.isnan(metadata.loc[index, column_metadata]) and not np.isnan(data_processed.loc[el, index]) and metadata.loc[index, column_color] == value]
                        if len(indices_processed_nonan) < 2 or metadata.loc[indices_processed_nonan, column_metadata].nunique() < 2:
                            continue
                        x = [np.min(metadata.loc[indices_processed_nonan, column_metadata]), np.max(metadata.loc[indices_processed_nonan, column_metadata])]
                        coef = np.polyfit(metadata.loc[indices_processed_nonan, column_metadata], data_processed.loc[el, indices_processed_nonan], 1)
                        linreg = np.poly1d(coef)
                        ax_scatter_processed.plot(x, linreg(x), c="k")
                else:
                    indices_processed_nonan = [index for index in indices_processed if not np.isnan(metadata.loc[index, column_metadata]) and not np.isnan(data_processed.loc[el, index])]
                    x = x_lim
                    coef = np.polyfit(metadata.loc[indices_processed_nonan, column_metadata], data_processed.loc[el, indices_processed_nonan], 1)
                    linreg = np.poly1d(coef)
                    ax_scatter_processed.plot(x, linreg(x), c="k")

    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_decision_boundary_estimation_curve(data_origin, metadata, method="response-binned-splines", outfile="Decision_boundary_estimation.png", sample_type_column=None, sample_type=None, size=(5, 5), n_knots=3, boundary=0.5, detection_proportion_cap=1, x_lim=None, x_label="Mean(log2(Abundance))", plot_all_fits=True, fontsize=15):
    """绘制缺失类型估计的决策边界曲线（完整度随丰度的变化）。

    与 metrics/imputation/missingness.py 的 detection_probability_curve 对应，
    用多种 logistic 变体拟合「平均丰度 ↔ 完整度」，在 boundary 处标出决策边界，
    用于可视化 HA（高丰度）/LA（低丰度）缺失的划分阈值。

    Args:
        method: 拟合方法，见 detection_probability_curve。
        boundary: 完整度阈值，用于标出决策边界。
        plot_all_fits: 是否叠加所有拟合曲线（否则只画选中的方法）。
    """
    def func1_logitlinear(x, b0, b1):
        return b0 + b1 * x

    def func2_logitlinear_df(X, b):
        return np.sum(X * b, axis=1)

    def func3_capped_logitlinear(x, b0, b1):
        return detection_proportion_cap * np.exp(b0 + b1 * x) / (1 + np.exp(b0 + b1 * x))

    def func4_logitlinear_biascorrected(X, b0, b1):
        return b0 + b1 * X["Avg Log2 Abundance"] - (0.5 * (b1 ** 2) * X["Var Log2 Abundance"])

    indices_origin = get_indices_by_type(data_origin, metadata, sample_type_column=sample_type_column, sample_type=sample_type)

    means = data_origin[indices_origin].mean(axis=1)
    variances = data_origin[indices_origin].var(axis=1, ddof=1)
    missingness = data_origin[indices_origin].isnull().mean(axis=1)

    res_df = pd.DataFrame({
        "Avg Log2 Abundance": means,
        "Var Log2 Abundance": variances,
        "Completeness": 1 - missingness,
        "Logit Completeness": np.log((1 - missingness) / missingness)
    }).replace([-np.inf, np.inf], np.nan).dropna(subset=["Avg Log2 Abundance", "Completeness"])
    res_df.sort_values(by="Avg Log2 Abundance", inplace=True)

    cmap = mpl.colormaps["viridis"]
    N = 6

    fits = {"Completeness pred_logit-linear": cmap(0 / (N - 1)),
            "Completeness pred_logit-linear-fit": cmap(1 / (N - 1)),
            "Completeness pred_logit-linear-splines": cmap(2 / (N - 1)),
            "Completeness pred_logit-linear-capped": cmap(3 / (N - 1)),
            "Completeness pred_logit-linear-biascorrected": cmap(4 / (N - 1)),
            "Completeness pred_response-binned-splines": cmap(5 / (N - 1))}

    X = sm.add_constant(res_df["Avg Log2 Abundance"])
    model = sm.GLM(res_df["Completeness"], X, family=sm.families.Binomial())
    result = model.fit()
    intercept, coef = result.params
    res_df["Completeness pred_logit-linear"] = 1 / (1 + np.exp(-func1_logitlinear(res_df["Avg Log2 Abundance"], intercept, coef)))

    popt, pcov = curve_fit(func1_logitlinear, res_df.dropna(subset="Logit Completeness")["Avg Log2 Abundance"], res_df.dropna(subset="Logit Completeness")["Logit Completeness"], method="trf", loss="cauchy")
    res_df["Completeness pred_logit-linear-fit"] = 1 / (1 + np.exp(-func1_logitlinear(res_df["Avg Log2 Abundance"], *popt)))

    indices = res_df.dropna(subset=["Avg Log2 Abundance", "Completeness", "Logit Completeness"]).index
    X = sm.add_constant(res_df.loc[indices, "Avg Log2 Abundance"])
    spline = SplineTransformer(n_knots=n_knots, degree=1)
    splines = spline.fit_transform(res_df.loc[indices, "Avg Log2 Abundance"].to_numpy().reshape(-1, 1), res_df.loc[indices, "Logit Completeness"])
    X = sm.add_constant(splines)
    model = sm.GLM(res_df.loc[indices, "Completeness"], X, family=sm.families.Binomial())
    result = model.fit()
    popt = result.params
    res_df.loc[indices, "Completeness pred_logit-linear-splines"] = 1 / (1 + np.exp(-func2_logitlinear_df(X=X, b=popt.to_numpy().reshape(1, -1))))

    popt, pcov = curve_fit(func3_capped_logitlinear, res_df["Avg Log2 Abundance"], res_df["Completeness"], bounds=([-np.inf, 0], [np.inf, 1]))
    res_df["Completeness pred_logit-linear-capped"] = func3_capped_logitlinear(res_df["Avg Log2 Abundance"], *popt)

    indices = res_df.dropna().index
    popt, pcov = curve_fit(func4_logitlinear_biascorrected, res_df.loc[indices], res_df.loc[indices, "Logit Completeness"])
    logit_completeness = func4_logitlinear_biascorrected(res_df.dropna(), *popt)
    popt, pcov = curve_fit(func1_logitlinear, res_df.loc[indices, "Avg Log2 Abundance"], logit_completeness)
    res_df.loc[indices, "Completeness pred_logit-linear-biascorrected"] = 1 / (1 + np.exp(-func1_logitlinear(res_df.loc[indices, "Avg Log2 Abundance"], *popt)))

    res_df["response_bin"] = pd.qcut(res_df["Completeness"], q=100, duplicates="drop")
    grouped = res_df.groupby("response_bin", observed=False).agg(abundance_mean=("Avg Log2 Abundance", "median"), detection_mean=("Completeness", "median")).dropna()
    X = sm.add_constant(grouped["abundance_mean"])
    y = grouped["detection_mean"]
    model = sm.GLM(y, X, family=sm.families.Binomial())
    result = model.fit()
    intercept, coef = result.params
    res_df["Completeness pred_response-binned-splines"] = 1 / (1 + np.exp(-func1_logitlinear(res_df["Avg Log2 Abundance"], intercept, coef)))

    decision_boundary = res_df.loc[(res_df["Completeness pred_" + method].dropna() >= boundary).idxmax(), "Avg Log2 Abundance"]

    fig, ax = plt.subplots()
    fig.set_size_inches(size)

    ax.scatter(means, 1 - missingness, alpha=1, c="w", zorder=1)
    ax.scatter(means, 1 - missingness, alpha=0.1, zorder=2)

    if not x_lim:
        x_lim = (np.min(means) - 0.2, np.max(means) + 0.2)

    for fit, color in fits.items():
        if fit.split("_")[-1] == method:
            ax.plot(res_df["Avg Log2 Abundance"], res_df[fit], ls="-", alpha=1, lw=2, c=color, label=fit.split("_")[-1], zorder=20)
        elif plot_all_fits:
            ax.plot(res_df["Avg Log2 Abundance"], res_df[fit], ls="--", alpha=1, lw=2, c=color, label=fit.split("_")[-1], zorder=3)

    ax.plot(x_lim, [boundary, boundary], c="k", ls=":", zorder=4)
    ax.plot([decision_boundary, decision_boundary], [0, 1], c="k", ls=":", zorder=5)

    ax.set_xlim(x_lim)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=fontsize)

    ax.set_xlabel(x_label, fontsize=fontsize)
    ax.set_ylabel("Completeness", fontsize=fontsize)
    ax.set_title("Decision Boundary: {:.2f}".format(decision_boundary), fontsize=fontsize)

    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=fontsize)
    ax.set_axisbelow(True)
    ax.grid()

    plt.savefig(outfile, bbox_inches="tight")


def plot_correlation_distribution(data_origin, metadata, data_processed=None, sample_type=None, sample_type_column=None, column_metadata="Order", data_type="continuous", seed=42, nbins=50, size=(10, 5), fontsize=15, fontsize_legend=15, outfile="Correlation_distribution.png", use_same_random=True, legend_loc="upper right", step=""):
    """绘制协变量与强度的相关分布，并与随机分布（打乱协变量）对比。

    Args:
        column_metadata: 协变量元数据列。
        data_type: "continuous" / "ordinal" / "nominal"。
        use_same_random: 处理前/后用同一份随机协变量。
    """
    try:
        metadata[column_metadata] = pd.to_numeric(metadata[column_metadata])
    except Exception:
        raise TypeError("Meta data column needs to be numeric.")

    if data_processed is not None:
        indices_origin, indices_processed = get_indices_by_type(data_origin, metadata, data_processed, sample_type_column, sample_type)
    else:
        indices_origin = get_indices_by_type(data_origin, metadata, data_processed, sample_type_column, sample_type)

    corr_peptide = get_property(data_origin, indices_origin, metadata, column_metadata=column_metadata, data_type=data_type, take_abs=False)
    corr_peptide_random = get_property(data_origin, indices_origin, metadata, column_metadata=column_metadata, data_type=data_type, shuffle=True, seed=seed)

    range_min_origin = np.min((np.min(corr_peptide), np.min(corr_peptide_random)))
    range_max_origin = np.max((np.max(corr_peptide), np.max(corr_peptide_random)))

    hist_corr_origin = np.histogram(corr_peptide, bins=nbins, range=(range_min_origin, range_max_origin))
    hist_corr_random_origin = np.histogram(corr_peptide_random, bins=nbins, range=(range_min_origin, range_max_origin))

    if data_processed is not None:
        corr_peptide = get_property(data_processed, indices_processed, metadata, column_metadata=column_metadata, data_type=data_type, take_abs=False)
        if not use_same_random:
            corr_peptide_random = get_property(data_processed, indices_processed, metadata, column_metadata=column_metadata, data_type=data_type, shuffle=True, seed=seed)

        range_min_processed = np.min((np.min(corr_peptide), np.min(corr_peptide_random)))
        range_max_processed = np.max((np.max(corr_peptide), np.max(corr_peptide_random)))

        hist_corr_processed = np.histogram(corr_peptide, bins=nbins, range=(range_min_origin, range_max_origin))
        if not use_same_random:
            hist_corr_random_processed = np.histogram(corr_peptide_random, bins=nbins, range=(range_min_origin, range_max_origin))
        else:
            hist_corr_random_processed = hist_corr_random_origin

    if data_processed is not None:
        x_min = np.min((range_min_origin, range_min_processed))
        x_max = np.max((range_max_origin, range_max_processed))
        y_max = np.max((np.max((np.max(hist_corr_origin[0]), np.max(hist_corr_random_origin[0]))), np.max((np.max(hist_corr_processed[0]), np.max(hist_corr_random_processed[0])))))
    else:
        x_min = range_min_origin
        x_max = range_max_origin
        y_max = np.max((np.max(hist_corr_origin[0]), np.max(hist_corr_random_origin[0])))

    fig = plt.figure(figsize=size)
    fig.set_size_inches(size)

    if data_processed is not None:
        gs = GridSpec(1, 2, width_ratios=[0.5, 0.5], hspace=0.05, wspace=0.05)
    else:
        gs = GridSpec(1, 1, hspace=0.05)

    ax_origin = fig.add_subplot(gs[0, 0])
    ax_origin.bar((hist_corr_origin[1][:-1] + hist_corr_origin[1][1:]) / 2, hist_corr_origin[0], alpha=1, color="w", width=hist_corr_origin[1][1] - hist_corr_origin[1][0])
    ax_origin.bar((hist_corr_random_origin[1][:-1] + hist_corr_random_origin[1][1:]) / 2, hist_corr_random_origin[0], alpha=1, color="w", width=hist_corr_random_origin[1][1] - hist_corr_random_origin[1][0])
    ax_origin.bar((hist_corr_origin[1][:-1] + hist_corr_origin[1][1:]) / 2, hist_corr_origin[0], alpha=0.5, color="C0", width=hist_corr_origin[1][1] - hist_corr_origin[1][0], label=column_metadata)
    ax_origin.bar((hist_corr_random_origin[1][:-1] + hist_corr_random_origin[1][1:]) / 2, hist_corr_random_origin[0], alpha=0.5, color="C1", width=hist_corr_random_origin[1][1] - hist_corr_random_origin[1][0], label="Random")

    ax_origin.tick_params(labelsize=fontsize)
    if data_type == "continuous":
        ax_origin.set_xlabel("Pearson R", fontsize=fontsize)
    elif data_type == "ordinal":
        ax_origin.set_xlabel("Spearman R", fontsize=fontsize)
    elif data_type == "nominal":
        ax_origin.set_xlabel("Point biserial R", fontsize=fontsize)
    ax_origin.set_ylabel("Occurence", fontsize=fontsize)
    ax_origin.set_axisbelow(True)
    ax_origin.grid(axis="y")
    ax_origin.set_xlim(x_min, x_max)
    ax_origin.set_ylim(0, y_max * 1.05)

    if data_processed is not None:
        ax_processed = fig.add_subplot(gs[0, 1])
        ax_processed.bar((hist_corr_processed[1][:-1] + hist_corr_processed[1][1:]) / 2, hist_corr_processed[0], alpha=1, color="w", width=hist_corr_processed[1][1] - hist_corr_processed[1][0])
        ax_processed.bar((hist_corr_random_processed[1][:-1] + hist_corr_random_processed[1][1:]) / 2, hist_corr_random_processed[0], alpha=1, color="w", width=hist_corr_random_processed[1][1] - hist_corr_random_processed[1][0])
        ax_processed.bar((hist_corr_processed[1][:-1] + hist_corr_processed[1][1:]) / 2, hist_corr_processed[0], alpha=0.5, color="C0", width=hist_corr_processed[1][1] - hist_corr_processed[1][0])
        ax_processed.bar((hist_corr_random_processed[1][:-1] + hist_corr_random_processed[1][1:]) / 2, hist_corr_random_processed[0], alpha=0.5, color="C1", width=hist_corr_random_processed[1][1] - hist_corr_random_processed[1][0])

        ax_processed.tick_params(labelsize=fontsize)
        if data_type == "continuous":
            ax_processed.set_xlabel("Pearson R", fontsize=fontsize)
        elif data_type == "ordinal":
            ax_processed.set_xlabel("Spearman R", fontsize=fontsize)
        elif data_type == "nominal":
            ax_processed.set_xlabel("Point biserial R", fontsize=fontsize)
        ax_processed.set_ylabel("")
        ax_processed.set_yticklabels([])
        ax_processed.set_axisbelow(True)
        ax_processed.grid(axis="y")
        ax_processed.set_xlim(x_min, x_max)
        ax_processed.set_ylim(0, y_max * 1.05)

        ax_origin.set_title("Before " + step, fontsize=fontsize)
        ax_processed.set_title("After " + step, fontsize=fontsize)

    try:
        ax_origin.legend(loc=legend_loc, fontsize=fontsize_legend)
    except Exception:
        ax_origin.legend(loc="best", fontsize=fontsize_legend)
        print("legend_loc not found. Using best")

    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_imputation_vs_covariate(data_origin, metadata, mask, column_metadata="Order", sample_type=None, sample_type_column=None, size=(5, 5), fontsize=15, fontsize_legend=15, outfile="Imputation.png", detailed=True, imputation_value=99):
    """绘制插补（或过滤）随协变量的变化。

    Args:
        mask: 插补掩码（detailed=True）/过滤掩码（detailed=False）。
        detailed: 是否分别画每种缺失类型。
    """
    try:
        metadata[column_metadata] = pd.to_numeric(metadata[column_metadata])
    except Exception:
        raise TypeError("Meta data column needs to be numeric.")

    indices_origin = get_indices_by_type(data_origin, metadata, sample_type_column=sample_type_column, sample_type=sample_type)

    fig, ax = plt.subplots()
    fig.set_size_inches(size)
    x = metadata.loc[indices_origin, column_metadata]

    if detailed:
        mask.fillna("0", inplace=True)
        mask_entries = np.unique(mask.values)
        for entry in mask_entries:
            if entry != "0":
                count_entry = (mask == entry).sum()
                ax.plot(x, count_entry[indices_origin], label=entry)

        imputation_comp = (mask != "0").sum()
        ax.plot(x, imputation_comp[indices_origin], c="k", ls="--", label="Total")
    else:
        if any(mask == "HA") or any(mask == "LA") or any(mask == "ProtAbsence") or any("ProtAbsence/HA") or any("ProtAbsence/LA"):
            mask = mask.isna().astype(float) * 0.99
        temp_mask = mask.map(lambda x: int(str(float(x)).split(".")[-1]))
        imputed_precs = (temp_mask != imputation_value).sum(axis=0)
        ax.plot(x, imputed_precs[indices_origin], c="k", ls="--", label="Total")

    ax.tick_params(which="both", labelsize=fontsize)
    ax.set_xlabel(column_metadata, fontsize=fontsize)
    ax.set_ylabel("Occurence", fontsize=fontsize)
    if detailed:
        ax.set_ylim(0, np.max(imputation_comp[indices_origin]) * 1.1)
    else:
        ax.set_ylim(0, np.max(imputed_precs[indices_origin]) * 1.1)

    ax.legend(loc="center left", fontsize=fontsize_legend, bbox_to_anchor=(1, 0.5))
    ax.set_axisbelow(True)
    ax.grid()

    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_distribution_hist(data, outfile="Normalisation_factors.png", size=(5, 5), fontsize=15, xlabel="Normalisation factors", transform=False, base=2, nbins=20, use_log_axis=False, baseline=None):
    """绘制分布直方图（如归一化因子）。

    Args:
        data: 待绘制数据（pd.Series）。
        transform: 是否先做反对数变换（base**data）。
        baseline: 可选基线竖线。
    """
    if transform:
        data = base ** data

    fig, ax = plt.subplots()
    fig.set_size_inches(size)

    data_hist = np.histogram(data, bins=nbins)
    ax.bar((data_hist[1][:-1] + data_hist[1][1:]) / 2, data_hist[0], alpha=1, color="C0", width=data_hist[1][1] - data_hist[1][0])

    if baseline is not None:
        ax.plot([baseline, baseline], [0, np.max(data_hist[0]) + 1], c="k", ls="--", lw=2)

    if use_log_axis:
        ax.set_yscale("log")

    ax.tick_params(axis="both", labelsize=fontsize)
    ax.set_ylabel("Occurence", fontsize=fontsize)
    ax.set_xlabel(xlabel, fontsize=fontsize)

    ax.set_axisbelow(True)
    ax.grid()

    plt.savefig(outfile, bbox_inches="tight")
    return


def plot_completeness_vs_abundance_scatter(data_origin, metadata, sample_type=None, sample_type_column=None, outfile="Completness_vs_Abundance.png", size=(7.5, 7.5), fontsize=15, axis=1, gridsize=25, n_bins=25, cmap="inferno", bins_setup="log", x_label="Mean(log2(Abundance))", y_label="Completeness"):
    """绘制完整度随丰度变化的六边形分箱散点图（含边缘直方图）。

    用于观察缺失是否随丰度系统性变化（MNAR 的典型特征）。
    """
    indices_origin = get_indices_by_type(data_origin, metadata, sample_type_column=sample_type_column, sample_type=sample_type)

    cmap_ = plt.get_cmap(cmap)
    color_hist = cmap_(0.5)

    fig = plt.figure()
    fig.set_size_inches(size)
    gs = GridSpec(3, 4, height_ratios=[11 / 6, 1 / 6, 10], width_ratios=[10, 2 / 3, 2 / 3, 2 / 3], hspace=0.01, wspace=0.01)

    abundance = data_origin[indices_origin].mean(axis=axis)
    completeness = 1 - data_origin[indices_origin].isna().sum(axis=axis) / data_origin[indices_origin].shape[1]

    x_lim = (np.min(abundance), np.max(abundance))
    y_lim = (np.min(completeness), np.max(completeness))

    ax_hex = fig.add_subplot(gs[2, 0])
    im = ax_hex.hexbin(abundance, completeness, gridsize=gridsize, cmap=cmap_, bins=bins_setup)

    ax_hex.tick_params(axis="both", labelsize=fontsize)
    ax_hex.set_xlabel(x_label, fontsize=fontsize)
    ax_hex.set_ylabel(y_label, fontsize=fontsize)
    ax_hex.set_xlim(x_lim)
    ax_hex.set_ylim(y_lim)
    ax_hex.set_axisbelow(True)
    ax_hex.grid()

    ax_hist_x = fig.add_subplot(gs[:2, 0])
    ax_hist_x.axis("off")
    hist_abundance = np.histogram(abundance, range=x_lim, bins=n_bins, density=True)
    ax_hist_x.bar((hist_abundance[1][1:] + hist_abundance[1][:-1]) / 2, hist_abundance[0], color=color_hist, width=hist_abundance[1][1] - hist_abundance[1][0])
    ax_hist_x.set_xlim(x_lim)
    ax_hist_x.set_ylim(0, np.max(hist_abundance[0]))
    ax_hist_x.grid()

    ax_hist_y = fig.add_subplot(gs[2, 1:])
    ax_hist_y.axis("off")
    hist_completeness = np.histogram(completeness, range=y_lim, bins=n_bins, density=True)
    ax_hist_y.barh((hist_completeness[1][1:] + hist_completeness[1][:-1]) / 2, hist_completeness[0], color=color_hist, height=hist_completeness[1][1] - hist_completeness[1][0])
    ax_hist_y.set_xlim(0, np.max(hist_completeness[0]))
    ax_hist_y.set_ylim(y_lim)

    ax_cbar = fig.add_subplot(gs[0, 2])
    plt.colorbar(im, orientation="vertical", cax=ax_cbar)
    ax_cbar.tick_params(axis="y", labelsize=fontsize)
    for tick in ax_cbar.yaxis.get_majorticklabels():
        tick.set_verticalalignment("center")

    plt.savefig(outfile, bbox_inches="tight")


def plot_overall_completeness(data, metadata=None, column_metadata=None, size=(5, 5), outfile="Overall_Completeness.png", fontsize=15, fontsize_legend=11, x_label="Samples", y_label="Sorted precurssors", color_present="#6F15BD", color_abscent="#BD9915", legend_loc="upper left", plot_limits=True, limits=[1, 0.75, 0.5, 0.33]):
    """绘制每样本的完整性矩阵图（按完整度排序）。

    每个前体在每个样本的「存在/缺失」用色块表示，前体按完整度降序排列。
    """
    if column_metadata:
        try:
            order = pd.to_numeric(metadata[column_metadata])
        except Exception:
            raise TypeError("Meta data column needs to be numeric.")
    else:
        order = np.arange(0, data.shape[1])

    data_ = data.copy()
    data_.fillna(0, inplace=True)
    data_[data_ != 0] = 1

    sums_ = data_.T.sum().sort_values()[::-1]
    data_ = data_.loc[sums_.index]

    if plot_limits:
        limits_indices = []
        for limit in limits:
            try:
                limits_indices.append(np.where(data_.index == sums_[sums_ >= data_.shape[1] * limit].index[-1])[0][0])
            except Exception:
                limits_indices.append(0)

    limit_label = "Limits : "
    for ind, limit in enumerate(limits):
        if ind < len(limits) - 1:
            limit_label += "{:.2f}".format(limit) + ", "
        else:
            limit_label += "{:.2f}".format(limit)

    cmap = mpl.colors.ListedColormap([color_abscent, color_present])

    fig, ax = plt.subplots()
    fig.set_size_inches(size)
    ax.matshow(data_.iloc[:, order], cmap=cmap)

    if plot_limits:
        legend_elements = [Patch(facecolor=color_present, edgecolor=color_present, label="Present"),
                           Patch(facecolor=color_abscent, edgecolor=color_abscent, label="Absent"),
                           Line2D([0], [0], color="k", linestyle="--", label=limit_label)]
    else:
        legend_elements = [Patch(facecolor=color_present, edgecolor=color_present, label="Present"),
                           Patch(facecolor=color_abscent, edgecolor=color_abscent, label="Absent")]

    ax.legend(loc=legend_loc, handles=legend_elements, fontsize=fontsize_legend)

    if plot_limits:
        for limit in limits_indices:
            ax.plot([0, data_.shape[1]], [limit, limit], c="k", ls="--")

    ax.set_xlim(0, data_.shape[1])
    ax.set_xlabel(x_label, fontsize=fontsize)
    ax.set_ylabel(y_label, fontsize=fontsize)
    ax.tick_params(axis="both", labelsize=fontsize)
    ax.axes.get_xaxis().set_ticklabels([])
    ax.set_title("Overall Completeness: {:.2f}".format(sum(sums_) / (data_.shape[0] * data_.shape[1])), fontsize=fontsize)
    set_aspect_equal(ax)

    plt.savefig(outfile, bbox_inches="tight")
    return


# 测试一下
if __name__ == "__main__":
    from pathlib import Path

    from data.read_file import read_metadata, read_protein

    root = Path(__file__).parent.parent / "input" / "dyf"
    meta = read_metadata(root / "metadata.xlsx")
    pg = read_protein(root / "pg_matrix.tsv", meta)

    # read_protein 返回的 pg 已经是 protein × sample（行=蛋白，列=样本），
    # 与本模块绘图函数沿用 prePAIReD 的约定一致，直接传入即可。
    # 若数据来自 prepare 的返回值（sample × protein），则需先转置 pgT.T。
    data = pg

    import tempfile

    tmp = Path(tempfile.mkdtemp())

    # 完整度 vs 丰度 hexbin 图
    plot_completeness_vs_abundance_scatter(data, meta, outfile=str(tmp / "completeness.png"))
    print("已生成:", tmp / "completeness.png")

    # 决策边界曲线（与 missingness 三分类对应）
    plot_decision_boundary_estimation_curve(data, meta, outfile=str(tmp / "decision_boundary.png"))
    print("已生成:", tmp / "decision_boundary.png")

    # 整体完整度矩阵图
    plot_overall_completeness(data, metadata=meta, outfile=str(tmp / "overall_completeness.png"))
    print("已生成:", tmp / "overall_completeness.png")
