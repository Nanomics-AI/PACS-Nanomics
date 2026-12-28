"""比较各方法在共同完整蛋白上的 QC 波动与研究样本结构。"""
import numpy as np
import pandas as pd

from .pca import pca
from .scoring import linear_cv_pct


def compare_observed(frames, meta):
    """按样本角色分别取交集，返回配对信号、变异系数和主成分。"""
    qc = meta.role.eq("calibration")
    study = meta.role.eq("study")
    complete = np.logical_and.reduce([x.loc[qc].notna().all() for x in frames.values()])
    shared = np.logical_and.reduce([x.loc[study].notna().all() for x in frames.values()])
    if qc.sum() < 2 or not complete.any() or not shared.any():
        raise ValueError("缺少足够的 QC 重复或共同完整蛋白")
    scores, cv, signals = [], {}, []
    for method, matrix in frames.items():
        block = matrix.loc[qc, complete]
        cv[method] = linear_cv_pct(block)
        signals.append(block.assign(method=method, plate=meta.loc[qc, "plate"]))
        points, variance = pca(matrix.loc[study, shared], meta.loc[study], 3)
        if points is None or len(variance) < 3:
            raise ValueError(f"{method} 无法计算三个主成分")
        scores.append(points.assign(method=method, **{f"var{i}": v for i, v in enumerate(variance, 1)}))
    return pd.concat(signals), pd.DataFrame(cv).rename_axis("protein"), pd.concat(scores)
