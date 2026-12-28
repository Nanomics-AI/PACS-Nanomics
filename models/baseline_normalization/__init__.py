"""传统归一化方法，输入输出均为进样 × 蛋白的 log2 矩阵。"""
import numpy as np
from scipy.stats import rankdata


METHODS = ("center-median", "center-mean", "quantile")


def normalize(y, method):
    """仅调整观测值，保留原始缺失位置和编号。

    Args:
        y: 进样 × 蛋白的 log2 丰度表。
        method: center-median、center-mean 或 quantile。
    """
    if y.isna().all(axis=1).any():
        raise ValueError("存在无观测进样")
    if method == "center-median":
        centers = y.median(axis=1)
        return y.sub(centers - centers.median(), axis=0)
    if method == "center-mean":
        centers = y.mean(axis=1)
        return y.sub(centers - centers.mean(), axis=0)
    if method != "quantile":
        raise ValueError(f"未知传统归一化方法 {method}")

    # 缺失数量可不相同。将各进样经验分位数插值到共同网格，等权求平均。
    result = y.astype(float).copy()
    grid = np.linspace(0, 1, int(y.count(axis=1).max()))
    reference = np.nanquantile(y.to_numpy(float), grid, axis=1).mean(axis=1)
    for i, row in enumerate(y.to_numpy(float)):
        valid = np.isfinite(row)
        n = valid.sum()
        ranks = rankdata(row[valid], method="average")
        fractions = (ranks - 1) / (n - 1) if n > 1 else [0.5]
        result.iloc[i, valid] = np.interp(fractions, grid, reference)
    return result


def median_normalize(y):
    """对各进样的 log2 丰度做中位数中心化。

    Args:
        y: 进样 × 蛋白矩阵。
    """
    return normalize(y, "center-median")
