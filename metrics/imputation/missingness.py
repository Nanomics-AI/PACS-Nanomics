"""
缺失机制的细分类：把 MNAR 进一步拆分为「蛋白缺失（protein absent）」与
「肽段缺失但同蛋白其他肽段存在（protein observed）」，并对随机/非随机缺失做
高丰度（HA）与低丰度（LA）的判别。

三个核心函数直接搬自 prePAIReD（PrePAIReD/modules_python/module_imputation.py），
保留其算法逻辑与命名，仅把注释转为中文并适配本项目的矩阵轴向约定：

- assign_missingness：在前体（peptide/precursor）层判定「该蛋白在样本中是否完全
  缺失」。若某前体缺失、但同一蛋白组的其他前体仍被观测到，则属于
  protein observed（蛋白仍在）；若同一蛋白组的所有前体都缺失，则属于
  protein absent（蛋白整体缺失）。

- detection_probability_curve：对每个前体拟合「平均 log2 丰度 ↔ 完整度
  （Completeness）」的 logistic 回归，求出一个丰度阈值 decision_boundary，
  用于把缺失分成 HA（高丰度缺失，偏向随机缺失 MAR）与 LA（低丰度缺失，
  偏向非随机缺失 MNAR）。

- intensity_dependent_missingness_estimation：组合上述两步，对前体 × 样本矩阵
  的每个缺失位打上 HA / LA / ProtAbsence 三类标签之一。

注意：prePAIReD 的原始实现在「前体 × 样本」层工作，需要 id_mapping_df
（前体 → 蛋白的映射）。本项目标准矩阵是「蛋白 × 样本」，因此本模块提供
classify_missingness() 作为薄适配层，从肽段报告矩阵中提取该映射后调用原始逻辑，
并可选地把前体级三分类聚合回蛋白级。
"""

import numpy as np
import pandas as pd

import statsmodels.api as sm
from sklearn.preprocessing import SplineTransformer
from scipy.optimize import curve_fit


def assign_missingness(
    data_df,
    id_mapping_df,
    missingness_type="ProtAbsence",
    mask_df=None,
    precursor_col="Precursor.Id",
    protein_col="Protein.Group",
    on_filter_mask=True,
):
    """判定某蛋白在样本中是否「完全缺失」，返回前体级的蛋白缺失掩码。

    核心思想：把每个前体的缺失区分成两种情况——
    (1) 该前体缺失，但同一蛋白组的其他前体仍被观测到（蛋白仍在，标记为空）；
    (2) 该前体缺失，且同一蛋白组的所有前体都缺失（蛋白整体缺失，标记为
        missingness_type，默认 "ProtAbsence"）。

    原实现来自 prePAIReD（作者 BZ），保留逻辑不变。

    Args:
        data_df: 前体 × 样本强度矩阵，索引为前体编号，值为强度（如 DIA-NN 的
            Precursor.Quantity）。
        id_mapping_df: 前体 → 蛋白的映射表，需含 precursor_col 与 protein_col 两列。
        missingness_type: 返回掩码中用于标记「蛋白整体缺失」的字符串标签。
            默认 "ProtAbsence"。
        mask_df: 前体 × 样本的过滤掩码，值说明每个前体被过滤的原因。默认 None，
            此时由 data_df 本身判断「是否被观测到」。
        precursor_col: id_mapping_df 中前体编号列名。默认 "Precursor.Id"。
        protein_col: id_mapping_df 中蛋白组列名。默认 "Protein.Group"。
        on_filter_mask: 若为 True，把「被过滤掉的前体」也算作蛋白存在（即只看
            未过滤前体是否全部缺失）。默认 True。

    Returns:
        pd.DataFrame: 前体 × 样本的掩码，蛋白整体缺失处为 missingness_type，
            其余为空字符串。
    """
    # 复制输入，避免污染调用方；把 NaN 当作 0（未观测）处理。
    mask_mi_df = mask_df.copy() if mask_df is not None else data_df.copy()
    data_mi_df = data_df.copy()
    data_mi_df.replace(np.nan, 0, inplace=True)
    # 确保所有观测值取正（强度符号对「是否存在」判定无关）。
    data_mi_df = data_mi_df.abs()

    # 用前体 → 蛋白映射为行列建立 MultiIndex，便于按蛋白分组。
    data_mi_df.index = pd.MultiIndex.from_frame(
        id_mapping_df.set_index(precursor_col, drop=False).loc[
            data_mi_df.index, [precursor_col, protein_col]
        ]
    )
    mask_mi_df.index = pd.MultiIndex.from_frame(
        id_mapping_df.set_index(precursor_col, drop=False).loc[
            mask_mi_df.index, [precursor_col, protein_col]
        ]
    )
    # 按蛋白组排序，保证分组顺序稳定。
    data_mi_df.sort_index(axis=0, level=protein_col, inplace=True)

    # 在蛋白层生成「是否存在」掩码（True=蛋白在，False=蛋白整体缺失）。
    if on_filter_mask:
        # 被过滤的前体也算蛋白存在：掩码值 >=1 表示该前体至少被观测/保留过。
        missingness_mask_df = (mask_mi_df >= 1).groupby(level=protein_col).sum() > 0
        missingness_mask_df = missingness_mask_df.loc[
            data_mi_df.index.get_level_values(protein_col).unique(),
            data_mi_df.columns,
        ]
    else:
        # 只看过滤后仍保留的前体是否被观测到。
        missingness_mask_df = data_mi_df.groupby(level=protein_col).sum() > 0

    # 把所有缺失值替换为 -1。
    missingness_df = data_mi_df.replace(0, -1)
    # 与蛋白层掩码相乘：蛋白整体缺失处为 0，随机缺失处为 -1，观测处为 >0。
    missingness_df = missingness_df.mul(missingness_mask_df, axis=0, level=protein_col)

    # 反转标签：0（蛋白整体缺失）→ True，其余 → False。
    missingness_df = missingness_df == 0

    # True → missingness_type，False → 空字符串。
    missingness_df.replace(False, "", inplace=True)
    missingness_df.replace(True, missingness_type, inplace=True)
    return missingness_df


def detection_probability_curve(
    data_df,
    axis=1,
    boundary=0.5,
    detection_proportion_cap=1,
    method="logit-linear",
    n_knots=3,
):
    """对每个前体拟合「平均丰度 ↔ 完整度」logistic 回归，求缺失分类阈值。

    改编自 Li 与 Smyth 的方法（Bioinformatics 39(5):btad200）。对每个前体计算
    平均 log2 丰度与完整度（1 − 缺失率），拟合若干 logistic 变体，最终在
    boundary（完整度阈值）处反解出一个丰度阈值 decision_boundary，用于把前体
    分成高丰度（HA）与低丰度（LA）两类。

    原实现来自 prePAIReD（作者 SB、BZ），保留逻辑不变。

    Args:
        data_df: 前体 × 样本强度矩阵。
        axis: 计算均值/方差的轴向，1 表示前体为行（默认），0 表示前体为列。
        boundary: 用于反解决策边界的完整度阈值。默认 0.5。
        detection_proportion_cap: 完整度预测的渐进上限，0 < cap <= 1。默认 1。
        method: 拟合方法，可选 "logit-linear"、"logit-linear-fit"、
            "logit-linear-splines"、"logit-linear-capped"、
            "logit-linear-biascorrected"、"response-binned-splines"。
            默认 "logit-linear"。
        n_knots: method == "logit-linear-splines" 时的样条结点数。默认 3。

    Returns:
        decision_boundary: 计算得到的丰度阈值（LA/HA 分类界），保留两位小数。
        res_df: 含每个前体的平均丰度、方差、完整度与预测完整度的 DataFrame。
    """
    # 各拟合方法内部的 logit 线性函数定义。
    def func1_logitlinear(x, b0, b1):
        return b0 + b1 * x

    def func2_logitlinear_df(X, b):
        return np.sum(X * b, axis=1)

    def func3_capped_logitlinear(x, b0, b1):
        return detection_proportion_cap * np.exp(b0 + b1 * x) / (1 + np.exp(b0 + b1 * x))

    def func4_logitlinear_biascorrected(X, b0, b1):
        return b0 + b1 * X["Avg Log2 Abundance"] - (0.5 * (b1**2) * X["Var Log2 Abundance"])

    # 计算每个前体的均值、方差与缺失率。
    means = data_df.mean(axis=axis)
    variances = data_df.var(axis=axis, ddof=1)
    missingness = data_df.isnull().mean(axis=axis)

    res_df = pd.DataFrame(
        {
            "Avg Log2 Abundance": means,
            "Var Log2 Abundance": variances,
            "Completeness": 1 - missingness,
            "Logit Completeness": np.log((1 - missingness) / missingness),
        }
    ).replace([-np.inf, np.inf], np.nan).dropna(subset=["Avg Log2 Abundance", "Completeness"])
    # 按丰度排序，保证拟合曲线单调可读。
    res_df.sort_values(by="Avg Log2 Abundance", inplace=True)

    if method == "logit-linear":
        X = sm.add_constant(res_df["Avg Log2 Abundance"])
        model = sm.GLM(res_df["Completeness"], X, family=sm.families.Binomial())
        result = model.fit()
        intercept, coef = result.params
        res_df["Completeness pred"] = 1 / (
            1 + np.exp(-func1_logitlinear(res_df["Avg Log2 Abundance"], intercept, coef))
        )
    elif method == "logit-linear-fit":
        popt, _ = curve_fit(
            func1_logitlinear,
            res_df.dropna(subset="Logit Completeness")["Avg Log2 Abundance"],
            res_df.dropna(subset="Logit Completeness")["Logit Completeness"],
            method="trf",
            loss="cauchy",
        )
        res_df["Completeness pred"] = 1 / (
            1 + np.exp(-func1_logitlinear(res_df["Avg Log2 Abundance"], *popt))
        )
    elif method == "logit-linear-splines":
        indices = res_df.dropna(subset=["Avg Log2 Abundance", "Completeness", "Logit Completeness"]).index
        spline = SplineTransformer(n_knots=n_knots, degree=1)
        splines = spline.fit_transform(
            res_df.loc[indices, "Avg Log2 Abundance"].to_numpy().reshape(-1, 1),
            res_df.loc[indices, "Logit Completeness"],
        )
        X = sm.add_constant(splines)
        model = sm.GLM(res_df.loc[indices, "Completeness"], X, family=sm.families.Binomial())
        result = model.fit()
        popt = result.params
        res_df.loc[indices, "Completeness pred"] = 1 / (
            1 + np.exp(-func2_logitlinear_df(X=X, b=popt.to_numpy().reshape(1, -1)))
        )
    elif method == "logit-linear-capped":
        popt, _ = curve_fit(
            func3_capped_logitlinear,
            res_df["Avg Log2 Abundance"],
            res_df["Completeness"],
            bounds=([-np.inf, 0], [np.inf, 1]),
        )
        res_df["Completeness pred"] = func3_capped_logitlinear(res_df["Avg Log2 Abundance"], *popt)
    elif method == "logit-linear-biascorrected":
        indices = res_df.dropna().index
        popt, _ = curve_fit(func4_logitlinear_biascorrected, res_df.loc[indices], res_df.loc[indices, "Logit Completeness"])
        logit_completeness = func4_logitlinear_biascorrected(res_df.dropna(), *popt)
        popt, _ = curve_fit(func1_logitlinear, res_df.loc[indices, "Avg Log2 Abundance"], logit_completeness)
        res_df.loc[indices, "Completeness pred"] = 1 / (
            1 + np.exp(-func1_logitlinear(res_df.loc[indices, "Avg Log2 Abundance"], *popt))
        )
    elif method == "response-binned-splines":
        # 先把响应变量（完整度）按分位数装箱，再对箱内中位数拟合。
        res_df["response_bin"] = pd.qcut(res_df["Completeness"], q=100, duplicates="drop")
        grouped = (
            res_df.groupby("response_bin", observed=False)
            .agg(abundance_mean=("Avg Log2 Abundance", "median"), detection_mean=("Completeness", "median"))
            .dropna()
        )
        X = sm.add_constant(grouped["abundance_mean"])
        y = grouped["detection_mean"]
        model = sm.GLM(y, X, family=sm.families.Binomial())
        result = model.fit()
        intercept, coef = result.params
        res_df["Completeness pred"] = 1 / (
            1 + np.exp(-func1_logitlinear(res_df["Avg Log2 Abundance"], intercept, coef))
        )

    # 在完整度阈值 boundary 处反解丰度阈值。
    decision_boundary = res_df.loc[
        (res_df["Completeness pred"].dropna() >= boundary).idxmax(), "Avg Log2 Abundance"
    ]
    return round(decision_boundary, 2), res_df


def intensity_dependent_missingness_estimation(
    data_df,
    axis=1,
    boundary=0.5,
    detection_proportion_cap=1,
    method="logit-linear",
    n_knots=3,
):
    """对每个前体的每个缺失位打上 HA 或 LA 标签（高/低丰度缺失）。

    先拟合 logistic 回归求丰度阈值 decision_boundary，再把前体按平均丰度
    分成高丰度（HA）与低丰度（LA）两组：HA 缺失偏向随机缺失（MAR），LA 缺失
    偏向非随机缺失（MNAR）。

    原实现来自 prePAIReD（作者 SB、BZ），保留逻辑不变。

    Args:
        data_df: 前体 × 样本强度矩阵。
        axis: 计算均值的轴向，1 表示前体为行（默认）。
        boundary: 完整度阈值，用于求丰度阈值。默认 0.5。
        detection_proportion_cap: 完整度预测的渐进上限。默认 1。
        method: logistic 拟合方法，见 detection_probability_curve。默认 "logit-linear"。
        n_knots: 样条结点数。默认 3。

    Returns:
        missingness_mask_df: 前体 × 样本掩码，缺失位标记为 "HA" 或 "LA"，
            非缺失位为空字符串。
        regression_df: 拟合过程表（平均丰度、方差、完整度与预测完整度）。
        decision_boundary: 丰度阈值。
    """
    decision_boundary, regression_df = detection_probability_curve(
        data_df,
        axis=axis,
        boundary=boundary,
        detection_proportion_cap=detection_proportion_cap,
        method=method,
        n_knots=n_knots,
    )

    ha_int = 2
    la_int = 3

    # 初始化缺失掩码：缺失为 1，观测为 0。
    missingness_mask_df = data_df.isnull()
    missingness_mask_df = missingness_mask_df.replace({False: 0, True: 1})
    # 按平均丰度把前体分成高丰度（HA）与低丰度（LA）两组。
    has = (data_df.mean(axis=axis) >= decision_boundary)
    has = has[has].index
    las = (data_df.mean(axis=axis) < decision_boundary)
    las = las[las].index
    missingness_mask_df.loc[has] = missingness_mask_df.loc[has] * ha_int
    missingness_mask_df.loc[las] = missingness_mask_df.loc[las] * la_int
    # 仍为 1 的位置是无法归类的缺失，重置为 0。
    missingness_mask_df.replace(1, 0, inplace=True)
    # 数值转字符串标签。
    missingness_mask_df.replace({np.nan: "", 0: "", ha_int: "HA", la_int: "LA"}, inplace=True)

    return missingness_mask_df, regression_df, decision_boundary


def classify_missingness(
    precursor_df,
    precursor_col="Precursor.Id",
    protein_col="Protein.Group",
    sample_cols=None,
    missingness_type="ProtAbsence",
    mask_df=None,
    on_filter_mask=True,
    method="logit-linear",
    boundary=0.5,
    aggregate_to_protein=True,
):
    """对前体 × 样本矩阵做完整的缺失机制三分类，可选聚合回蛋白层。

    这是面向本项目数据约定的薄适配层：输入「前体 × 样本」强度矩阵（其中
    precursor_col、protein_col 作为前导元数据列），内部先拆出前体 → 蛋白映射，
    再依次调用 assign_missingness（蛋白是否整体缺失）与
    intensity_dependent_missingness_estimation（HA/LA 分类），合并成三类掩码：
    "HA"（高丰度缺失，偏 MAR）、"LA"（低丰度缺失，偏 MNAR）、
    missingness_type（默认 "ProtAbsence"，蛋白整体缺失）。

    注意：prePAIReD 的缺失分类算法假设输入丰度已是 log2 尺度（0/负值视为
    未观测并转为 NaN）。本函数不做尺度变换，调用方需先完成 log2 化。

    Args:
        precursor_df: 前体 × 样本矩阵，需含 precursor_col 与 protein_col 列，
            其余列为样本强度。
        precursor_col: 前体编号列名。默认 "Precursor.Id"。
        protein_col: 蛋白组列名。默认 "Protein.Group"。
        sample_cols: 样本强度列名列表。默认 None，此时自动推断：排除
            precursor_col、protein_col 以及已知的搜库注释列（Protein.Names、
            Genes、Proteotypic、Stripped.Sequence、Modified.Sequence、
            Precursor.Charge、First.Protein.Description、Protein.Ids 等）后，
            保留能转成数值的列。若数据列结构特殊，建议显式传入（如从
            metadata 的 sample_id 推导），以免误判。
        missingness_type: 蛋白整体缺失的标签。默认 "ProtAbsence"。
        mask_df: 可选的前体级过滤掩码。默认 None。
        on_filter_mask: 是否把被过滤前体也算蛋白存在。默认 True。
        method: logistic 拟合方法。默认 "logit-linear"。
        boundary: 完整度阈值。默认 0.5。
        aggregate_to_protein: 若为 True，额外返回蛋白级三分类掩码（每个蛋白 ×
            样本取该蛋白下所有前体的最「严重」缺失类型：ProtAbsence >
            LA > HA > 空）。默认 True。

    Returns:
        combined: 前体 × 样本的三分类掩码（HA/LA/ProtAbsence/空）。
        mapping: 前体 → 蛋白的映射表（含 precursor_col、protein_col 两列）。
        protein_level: 若 aggregate_to_protein 为 True，返回蛋白 × 样本掩码，
            否则为 None。
        decision_boundary: 丰度阈值。
    """
    # 拆出前体 → 蛋白映射，其余列为样本强度。
    meta_cols = [precursor_col, protein_col]
    missing = [c for c in meta_cols if c not in precursor_df.columns]
    if missing:
        raise ValueError(f"前体矩阵缺少映射列：{missing}")

    mapping = precursor_df[meta_cols].copy()
    if sample_cols is None:
        # 自动推断样本强度列：排除映射列与常见搜库注释列，保留数值列。
        annotation_cols = {
            "Protein.Names",
            "Protein.Ids",
            "Genes",
            "First.Protein.Description",
            "Proteotypic",
            "Stripped.Sequence",
            "Modified.Sequence",
            "Precursor.Charge",
        }
        sample_cols = [
            c
            for c in precursor_df.columns
            if c not in meta_cols
            and c not in annotation_cols
            and pd.to_numeric(precursor_df[c], errors="coerce").notna().any()
        ]
    if not sample_cols:
        raise ValueError("无法确定样本强度列，请显式传入 sample_cols")

    intensity = precursor_df[sample_cols].apply(pd.to_numeric, errors="coerce").copy()
    intensity.index = mapping[precursor_col]

    # 蛋白是否整体缺失。
    absent = assign_missingness(
        intensity,
        mapping,
        missingness_type=missingness_type,
        mask_df=mask_df,
        precursor_col=precursor_col,
        protein_col=protein_col,
        on_filter_mask=on_filter_mask,
    )
    # HA / LA 分类。
    ha_la, regression_df, decision_boundary = intensity_dependent_missingness_estimation(
        intensity, axis=1, boundary=boundary, method=method
    )

    # 合并：HA/LA 标记随机/非随机缺失，蛋白整体缺失用 missingness_type 覆盖。
    combined = ha_la.copy()
    combined[absent == missingness_type] = missingness_type

    protein_level = None
    if aggregate_to_protein:
        # 蛋白级：取该蛋白下所有前体最「严重」的缺失类型。
        order = {"": 0, "HA": 1, "LA": 2, missingness_type: 3}
        rank = combined.replace(order)
        # 用前体 → 蛋白映射把前体级掩码聚合到蛋白级（取最大值 rank）。
        rank["__protein__"] = mapping.set_index(precursor_col).loc[rank.index, protein_col]
        protein_level = rank.groupby("__protein__")[sample_cols].max()
        # 把 rank 还原为标签。
        inv = {v: k for k, v in order.items()}
        protein_level = protein_level.replace(inv)

    return combined, mapping, protein_level, decision_boundary


# 测试一下
if __name__ == "__main__":
    import sys
    from pathlib import Path

    from data.files import read_matrix

    # 用 dyf 数据集的肽段矩阵做一次三分类演示。
    root = Path(__file__).parent.parent.parent / "input" / "dyf"
    pr_file = root / "pr_matrix.tsv"
    pr = read_matrix(pr_file)
    print("肽段矩阵形状:", pr.shape, file=sys.stderr)

    # 缺失分类算法假设 log2 尺度：先把 0/负值视为未观测转 NaN，再 log2。
    from data.read_file import read_metadata

    meta = read_metadata(root / "metadata.xlsx")
    sample_cols = [c for c in pr.columns if c in meta.index]
    pr_log2 = pr.copy()
    for c in sample_cols:
        pr_log2[c] = np.log2(pd.to_numeric(pr[c], errors="coerce").where(lambda s: s.gt(0)))

    combined, mapping, protein_level, boundary = classify_missingness(
        pr_log2,
        precursor_col="Precursor.Id",
        protein_col="Protein.Group",
        sample_cols=sample_cols,
        aggregate_to_protein=True,
    )
    print("丰度阈值 decision_boundary:", boundary, file=sys.stderr)
    print("前体级三分类计数:", file=sys.stderr)
    print(combined.replace("", pd.NA).stack().value_counts(dropna=True), file=sys.stderr)
    if protein_level is not None:
        print("蛋白级三分类掩码形状:", protein_level.shape, file=sys.stderr)
        print("蛋白级三分类计数:", file=sys.stderr)
        print(protein_level.replace("", pd.NA).stack().value_counts(dropna=True), file=sys.stderr)
