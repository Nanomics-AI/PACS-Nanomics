"""计算归一化方法比较所需的 QC 变异系数和进样丰度密度。"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from models.baseline_normalization import METHODS, normalize
from .scoring import linear_cv_pct


def normalization_cv(normalized, qc):
    """按完整输入归一化，再对各方法共同完整的 QC 蛋白计算线性尺度 CV。"""
    raw = normalized["Raw"]
    matrices = {"Raw": raw}
    for method in METHODS:
        if method == "center-median" and "omicsGMF" in normalized:
            matrix = normalized["omicsGMF"]
        else:
            matrix = normalize(raw, method)
        matrices[method] = matrix
    if "PACS3" in normalized:
        matrices["HELPs"] = normalized["PACS3"]
    complete = np.logical_and.reduce([frame.loc[qc].notna().all() for frame in matrices.values()])
    if not complete.any():
        raise ValueError("五组归一化比较缺少共同完整的 QC 蛋白")
    return pd.DataFrame({name: linear_cv_pct(frame.loc[qc, complete]) / 100
                         for name, frame in matrices.items()}).rename_axis("protein")


def normalization_density(matrices, meta):
    """用共同分箱估计每次进样的 log2 丰度密度，保留进样及板号。"""
    low = min(frame.min().min() for frame in matrices.values())
    high = max(frame.max().max() for frame in matrices.values())
    edges = np.histogram_bin_edges([low, high], bins=160)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = []
    for method, matrix in matrices.items():
        if not matrix.index.equals(meta.index):
            raise ValueError(f"{method} 进样顺序与元数据不一致")
        for sample, row in zip(matrix.index, matrix.to_numpy()):
            valid = row[np.isfinite(row)]
            if not valid.size:
                continue
            density = gaussian_filter1d(np.histogram(valid, bins=edges, density=True)[0], 1.5)
            rows.append(pd.DataFrame(dict(method=method, sample_id=sample, role=meta.at[sample, "role"],
                                          plate=meta.at[sample, "plate"], log2_intensity=centers,
                                          density=density)))
    return pd.concat(rows, ignore_index=True)


def normalization_summary(norm_cv):
    """按方法汇总 CV 分位数和中位数相对原始数据的差值。"""
    quartiles = norm_cv.quantile([.25, .5, .75]).T
    quartiles.columns = ["q25", "median_cv", "q75"]
    quartiles["change_vs_raw"] = quartiles.median_cv - quartiles.at["Raw", "median_cv"]
    return quartiles.rename_axis("method")
