"""探索性主成分分析和按独立材料汇总的差异分析。"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, ttest_ind_from_stats


def pca(y, meta):
    """在中心化 log2 丰度上分解进样协方差，缺失仅在 PCA 内按蛋白均值补齐。

    Args:
        y: 进样 × 蛋白矩阵。
        meta: 用于标注进样的元数据。
    """
    centered = y.sub(y.mean()).fillna(0).to_numpy()
    values, vectors = np.linalg.eigh(centered @ centered.T)
    values = np.maximum(values[::-1], 0)
    if values.sum() == 0:
        return None, []
    scores = meta[["role", "plate", "biological_group"]].copy()
    scores[["PC1", "PC2"]] = vectors[:, ::-1][:, :2] * np.sqrt(values[:2])
    return scores, (100 * values[:2] / values.sum()).tolist()


def differential(y, meta):
    """按材料取 log2 均值，逐对做 Welch 检验，在各对比内进行 BH 校正。

    Args:
        y: 进样 × 蛋白矩阵。
        meta: 含真实生物分组的元数据，QC 不参与。
    """
    m = meta.loc[meta.role.eq("study")]
    labels = m.groupby("material_id").biological_group
    if labels.nunique().gt(1).any():
        return None, "同一材料对应多个生物组，无法执行独立组检验"
    means = y.loc[m.index].groupby(m.material_id).mean()
    groups = dict(tuple(means.groupby(labels.first())))
    results = []
    for a, b in combinations(sorted(groups), 2):
        x, z = groups[a], groups[b]
        nx, nz = x.count(), z.count()
        sx, sz = x.std(), z.std()
        valid = (nx >= 2) & (nz >= 2) & ((sx > 0) | (sz > 0))
        if not valid.any():
            continue
        mx, mz = x.mean()[valid], z.mean()[valid]
        _, p = ttest_ind_from_stats(mz, sz[valid], nz[valid], mx, sx[valid], nx[valid],
                                    equal_var=False)
        results.append(pd.DataFrame(dict(reference=a, comparison=b, n_reference=nx[valid],
                                         n_comparison=nz[valid], log2FC=mz-mx, p=p,
                                         fdr=false_discovery_control(p))))
    if not results:
        return None, "可用组别、独立材料数或方差不足"
    return pd.concat(results).rename_axis("protein").reset_index(), None
