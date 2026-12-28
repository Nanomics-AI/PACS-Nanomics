"""以同一掩码、材料或板为配对单位，比较已拟合结果的差异。"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from sklearn.metrics import silhouette_samples

from .pca import pca
from .scoring import repeat_cv


def _swaps(n):
    """构造双侧交换检验的分配矩阵，小样本枚举，大样本固定随机种子。"""
    if n <= 12:
        return (np.arange(2**n)[:, None] >> np.arange(n) & 1).astype(bool)
    swaps = np.random.default_rng(20261229).integers(2, size=(8192, n)).astype(bool)
    swaps[0] = False
    return swaps


def paired_test(candidate, reference, metric, blocks=None):
    """在每个配对块内同步交换方法标签，差值统一为正数表示研究版改善。

    Args:
        candidate: 逐轮指标、材料 CV、逐样本轮廓系数或 QC × 完整蛋白的线性强度。
        reference: 同一顺序的参照值。
        metric: 指标名，板 ASW 按均值的绝对值比较。
        blocks: 观测到板号或材料的映射，默认一行一个块。
    """
    a, b = np.asarray(candidate, float), np.asarray(reference, float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("配对指标必须同形且均为有限值")
    ids = np.arange(len(a)) if blocks is None else pd.factorize(blocks)[0]
    if len(ids) != len(a) or len(ids) < 2 or min(ids) < 0:
        raise ValueError("配对单位无效")
    n = len(np.unique(ids))
    swaps = _swaps(n)[:, ids]
    if metric == "median_qc_cv_pct":
        # 消除每种方法的蛋白量纲差，缩放不改变各自原始 CV。
        a, b = a / a.mean(0), b / b.mean(0)
        # 以完整板为单位交换两套 QC 信号，每次用相同蛋白重算 CV 中位数。
        def stat(mask):
            """分块计算，避免为所有置换复制整张矩阵。"""
            out = []
            for i in range(0, len(mask), 64):
                w = mask[i:i+64].astype(float)
                total = a.sum(0) + w @ (b - a)
                square = (a*a).sum(0) + w @ (b*b - a*a)
                variance = np.maximum(square - total**2 / len(a), 0.) / (len(a) - 1)
                out.extend(np.median(100 * np.sqrt(variance) / (total / len(a)), axis=1))
            return np.asarray(out)
    else:
        def stat(mask):
            """匹配主表的汇总顺序，先聚合再取板号 ASW 绝对值。"""
            values = np.where(mask, b, a)
            if metric == "median_study_cv_pct":
                return np.median(values, axis=1)
            means = values.mean(axis=1)
            return np.abs(means) if metric == "plate_asw" else means
    left, right = stat(swaps), stat(~swaps)
    diff = left - right if metric == "asw" else right - left
    return dict(n=n, permutations=len(diff), candidate=left[0], reference_value=right[0],
                improvement=diff[0], p=float(np.mean(np.abs(diff) >= abs(diff[0]) - 1e-10)))


def observed_tests(frames, meta, cfg):
    """比较真实数据的 QC、重复材料和固定 PCA 上的轮廓贡献。

    Args:
        frames: 各方法的观测矩阵，须含 PACS3。
        meta: 同序元数据。
        cfg: 数据集的重复与分组声明。
    """
    study = meta.loc[meta.role.eq("study")]
    qc = meta.loc[meta.role.eq("calibration")]
    common = np.logical_and.reduce([x.loc[study.index].notna().all().to_numpy() for x in frames.values()])
    complete = np.logical_and.reduce([x.loc[qc.index].notna().all().to_numpy() for x in frames.values()])
    values = {}
    for name, x in frames.items():
        scores, _ = pca(x.loc[study.index, common], study)
        points = scores[["PC1", "PC2"]]
        series = {"median_qc_cv_pct": np.exp2(x.loc[qc.index, complete].to_numpy()),
                  "plate_asw": silhouette_samples(points, study.plate)}
        if cfg["has_biogrp"]:
            series["asw"] = silhouette_samples(points, study.biological_group)
        if cfg["repeat"]:
            series["median_study_cv_pct"] = repeat_cv(x, meta).set_index("material_id").cv_pct
        values[name] = series
    rows = []
    for ref, series in values.items():
        if ref == "PACS3":
            continue
        for key, b in series.items():
            a = values["PACS3"][key]
            if key == "median_qc_cv_pct":
                unit, blocks = "plate", qc.plate
            elif key == "median_study_cv_pct":
                unit, blocks = "material", None
                paired = pd.concat([a, b], axis=1).dropna()
                a, b = paired.iloc[:, 0], paired.iloc[:, 1]
            elif cfg["repeat"]:
                unit, blocks = "material", study.material_id
            else:
                unit, blocks = "plate", study.plate
            rows.append(dict(reference=ref, metric=key, unit=unit, source="observed",
                             **paired_test(a, b, key, blocks)))
    return pd.DataFrame(rows)


def simulated_tests(paired):
    """在同一数据集与缺失参数内，按同一掩码配对方法。

    Args:
        paired: 含每次重复各模型 MAE、分组 ASW 和板号 ASW 的长表。
    """
    rows = []
    for weight, frame in paired.groupby("mnar_weight"):
        for key in ["mae_common", "asw", "plate_asw"]:
            if frame[key].isna().all():
                continue
            wide = frame.pivot(index="case", columns="model", values=key)
            if len(wide) != 10:
                raise ValueError("每个参数必须有十轮配对结果")
            for ref in wide.columns.drop("PACS3"):
                rows.append(dict(reference=ref, metric=key, unit="mask", source="simulated",
                                 mnar_weight=weight, **paired_test(wide.PACS3, wide[ref], key)))
    return pd.DataFrame(rows)


def adjust_tests(rows):
    """对所有数据集、比较和指标统一执行 BH 校正，用星号标注双侧差异。

    Args:
        rows: 合并后的真实和模拟检验结果。
    """
    out = rows.copy()
    out["q"] = false_discovery_control(out.p.to_numpy(), method="bh")
    out["stars"] = np.select([out.q < .001, out.q < .01, out.q < .05], ["***", "**", "*"], default="ns")
    out["better"] = out.improvement.gt(1e-10)
    out["significant_gain"] = out.better & out.q.lt(.05)
    return out


def comparison_tests(signals, imputation=None):
    """对共同 QC 信号按板配对，对同一权重的插补误差按掩码配对。"""
    rows = []
    groups = {key: block.drop(columns=["method", "plate"]) for key, block in signals.groupby("method", sort=False)}
    for ref, method in combinations(groups, 2):
        a, b = groups[method], groups[ref]
        blocks = signals.loc[signals.method.eq(ref), "plate"]
        if blocks.nunique() >= 2:
            test = paired_test(np.exp2(a), np.exp2(b), "median_qc_cv_pct", blocks)
            rows.append(dict(method=method, reference=ref, unit="plate", metric="QC CV", **test))
    if imputation is not None:
        for weight, frame in imputation[imputation.mechanism == "ALL"].groupby("mnar_weight"):
            wide = frame.pivot(index="case", columns="method", values="mae")
            if len(wide) >= 2:
                test = paired_test(wide.PACS3, wide.omicsGMF, "mae")
                rows.append(dict(method="PACS3", reference="omicsGMF", unit="mask",
                                 metric="MAE", mnar_weight=weight, **test))
    return adjust_tests(pd.DataFrame(rows)) if rows else pd.DataFrame(
        columns=["method", "reference", "metric", "p", "q", "stars"])
