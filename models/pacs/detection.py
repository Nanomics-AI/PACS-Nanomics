"""仅用当前可见数据拟合丰度依赖的检出曲线。"""
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri


def adjust(y, prediction, technical, study, diagnostics=None, *, temper=False):
    """用带随机漏检的正态阈值模型近似缺失条件均值。

    Args:
        y: 当前可见的原始 log2 丰度，模拟遮蔽值必须已移除。
        prediction: 校正尺度的联合模型均值。
        technical: 将均值还原到仪器尺度的技术偏移。
        study: 研究样本布尔掩码。
        diagnostics: 接收拟合参数、原始联合预测的字典。
        temper: 按随机漏检下限收缩偏移，不读取模拟标签。
    """
    mu = (prediction + technical).loc[study].to_numpy()
    actual = y.loc[study].to_numpy()
    support = np.isfinite(mu)
    detected = np.isfinite(actual)
    missing = support & ~detected
    if not missing.any() or np.ptp(mu[support]) < 1e-8:
        return prediction
    # 等频分箱后用最高丰度区的检出率估计随机漏检上限。
    values = mu[support]
    bins = np.searchsorted(np.quantile(values, np.arange(1, 21) / 21), values)
    counts = np.bincount(bins)
    used = counts > 0
    centers = np.bincount(bins, weights=values)[used] / counts[used]
    rates = np.bincount(bins, weights=detected[support])[used] / counts[used]
    ceiling = rates[-2:].mean()
    if len(centers) < 3 or ceiling <= 0:
        return prediction
    slope, intercept = np.polyfit(centers, ndtri(np.clip(rates / ceiling, .01, .99)), 1)
    if slope <= 0:
        return prediction
    # 若潜在强度方差为 v，则条件均值向下偏移 v * 检出率导数 / 缺失率。
    residual = actual - mu
    n = np.isfinite(residual).sum(0)
    pooled = np.nanmean(residual**2)
    variance = (np.nansum(residual**2, axis=0) + 10 * pooled) / (n + 10)
    variance = np.minimum(variance, slope**-2)
    z = slope * mu[missing] + intercept
    density = np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)
    shift = variance[np.where(missing)[1]] * slope * ceiling * density / np.maximum(1 - ceiling * ndtr(z), 1e-8)
    if temper:
        # 用最高丰度两档估计随机漏检下限。蛋白漏检比例越接近该下限，
        # 下调依据越弱。十个等效观测将小样本比例向全局平滑。
        floor = 1. - ceiling
        rate = (missing.sum(0) + 10 * missing.sum() / support.sum()) / (support.sum(0) + 10)
        reliability = np.clip(1. - floor / np.maximum(rate, 1e-12), 0., 1.)
        if diagnostics is not None:
            diagnostics["random_floor"] = pd.DataFrame(dict(floor=floor, missing_rate=rate,
                                                             reliability=reliability), index=y.columns)
            diagnostics["untempered_shift"] = pd.DataFrame({"shift": shift})
        shift = shift * reliability[np.where(missing)[1]]
    result = prediction.copy()
    block = result.loc[study].to_numpy(copy=True)
    block[missing] -= shift
    result.loc[study] = block
    if diagnostics is not None:
        diagnostics["detection"] = pd.DataFrame([dict(slope=slope, intercept=intercept, ceiling=ceiling,
                                                       mean_shift=shift.mean())])
        diagnostics["joint_prediction"] = prediction.loc[study]
    return result
