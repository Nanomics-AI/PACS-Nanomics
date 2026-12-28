"""研究版 HELPS 归一化。所有中心、权重和投影都只从本折训练 QC 估计。"""
import numpy as np
import pandas as pd

from .routine_qc_calibration import build_help_design, fit_beta, qc_folds


CANDIDATES = {
    "helps-soft": ("soft",),
    "helps-weighted": ("weighted",),
    "helps-adaptive": ("median", "soft", "weighted", "weighted1", "strata", "strata1"),
}


def design(h, meta, train, method):
    """建立技术响应矩阵，覆盖不足时禁用，超过训练范围时连续收缩到边界。

    Args:
        h: 已对齐的进样 × 重标肽 log2 强度。
        meta: 已隐藏真实板号的元数据。
        train: 当前训练 QC 布尔掩码。
        method: 单个特征候选名。
    """
    name = "HELP median" if method == "median" else "HELP multidimensional"
    x, _, coverage, groups = build_help_design(h, meta, train, name)
    labels = ["median", "PC1", "PC2"][:x.shape[1]]
    weights = pd.Series(index=h.columns, dtype=float, name="weight")
    valid = h.loc[train].notna().mean().ge(.8)
    weights.loc[valid] = 1.
    if method not in ("median", "soft"):
        a = h.loc[:, valid].to_numpy() - meta.spike_log2.to_numpy()[:, None]
        center = np.nanmedian(a[train], axis=0)
        d = a - center
        # 用去公共漂移后的残差估计可靠性，避免惩罚能响应技术变化的肽段。
        residual = d[train] - np.nanmedian(d[train], axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(residual - np.nanmedian(residual, axis=0)), axis=0)
        w = 1 / np.maximum(mad, .05)
        w = np.clip(w / np.median(w), .25, 4.)
        weights.loc[valid] = w
        order = np.argsort(d, axis=1)
        cum = np.take_along_axis(np.isfinite(d) * w, order, axis=1).cumsum(axis=1)
        pos = (cum >= .5 * cum[:, -1:]).argmax(axis=1)
        med = np.nan_to_num(d[np.arange(len(d)), order[np.arange(len(d)), pos]])
        shape = np.nan_to_num(d - med[:, None]) * np.sqrt(w)
        columns, labels = [med], ["weighted_median"]
        if method.startswith("strata") and len(w) >= 6:
            low, _, high = np.array_split(center.argsort(), 3)
            columns.append(shape[:, low].mean(1) - shape[:, high].mean(1))
            labels.append("low_minus_high")
        k = int(method[-1]) if method[-1].isdigit() else 2
        _, _, vt = np.linalg.svd(shape[train], full_matrices=False)
        for i, direction in enumerate(vt[:k]):
            columns.append(shape @ direction)
            labels.append(f"PC{i+1}")
        x = np.column_stack(columns)
        x = (x - x[train].mean(0)) / np.maximum(x[train].std(0), .15)
    low, high = x[train].min(0), x[train].max(0)
    clipped = np.clip(x, low, high)
    distance = np.linalg.norm(x - clipped, axis=1)
    clipped[coverage < .8] = 0
    frame = pd.DataFrame(clipped, index=h.index, columns=["HELP_" + key for key in labels])
    return frame, coverage, groups, weights, distance


def calibrate(y, h, meta, seed, variant, diagnostics=None):
    """在同材料 QC 内三折选择特征，保留不足 2% 改善时不校正的选项。

    Args:
        y: 进样 × 蛋白 log2 表。
        h: 进样 × 重标肽表。
        meta: 运行信息，Plate 与生物组不参与校准。
        seed: 材料内分折种子。
        variant: 预设候选集合名称。
        diagnostics: 接收分折得分、最终设计和权重的字典。
    """
    neutral = meta.assign(plate="all")
    qc, folds = qc_folds(y, h, neutral, seed)
    methods = CANDIDATES[variant]
    rows = []
    for fold in range(3):
        train = qc & (folds != fold)
        for method in methods:
            frame, coverage, groups, _, _ = design(h, neutral, train, method)
            x = frame.to_numpy()
            offset = x @ fit_beta(y, x, coverage, groups).T
            for j in np.flatnonzero(qc & (folds == fold)):
                peers = train & meta.material_id.eq(meta.material_id.iloc[j]).to_numpy()
                diff = y.iloc[j].to_numpy() - y.loc[peers].to_numpy()
                if not np.isfinite(diff).any():
                    continue
                after = diff - (offset[j] - offset[peers])
                before = np.sqrt(np.nanmean(diff**2))
                ratio = max(np.sqrt(np.nanmean(after**2)), 1e-9) / max(before, 1e-9)
                rows.append((method, fold, meta.index[j], meta.material_id.iloc[j], ratio))
    scores = pd.DataFrame(rows, columns=["method", "fold", "run", "material", "ratio"])
    if scores.empty:
        raise ValueError("训练与验证 QC 无共同观测蛋白")
    mean = scores.groupby("method", sort=False).ratio.mean()
    worst = scores.groupby(["method", "material"]).ratio.mean().groupby(level=0).max()
    choices = [m for m in methods if mean[m] < .98 and worst[m] <= 1.05]
    selected = min(choices, key=mean.get) if choices else "median"
    frame, coverage, groups, weights, distance = design(h, neutral, qc, selected)
    x = frame.to_numpy()
    beta = fit_beta(y, x, coverage, groups)
    if not choices:
        beta.fill(0)
    initial = pd.DataFrame(x @ beta.T, index=y.index, columns=y.columns)
    if diagnostics is not None:
        diagnostics.update(help_design=frame, help_weights=weights.to_frame(),
                           help_scores=scores.assign(selected=scores.method.eq(selected) & bool(choices)),
                           help_support=pd.DataFrame(dict(coverage=coverage, distance=distance), index=y.index),
                           beta0=pd.DataFrame(beta.T, index=frame.columns, columns=y.columns))
    return initial, frame, coverage < .8
