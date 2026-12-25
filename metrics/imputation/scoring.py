"""
比较同一轮遮蔽后的插补。只在有真值的位置评价误差。
"""

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from metrics.analysis import pca


def restore_scale(masked, imputed, offsets):
    """将预测还原到原始 log2 尺度，核对技术偏移方向。

    Args:
        masked: 遮蔽后的原始输入。
        imputed: 模型输出的校正后插补矩阵。
        offsets: 该次拟合扣除的技术偏移矩阵。
    """
    for table in (imputed, offsets):
        if not table.index.equals(masked.index) or not table.columns.equals(
            masked.columns
        ):
            raise ValueError("预测、偏移与输入矩阵的轴不一致")
    raw = imputed + offsets
    observed = masked.notna().to_numpy()
    if not np.allclose(
        raw.to_numpy()[observed], masked.to_numpy()[observed], atol=1e-8, rtol=0
    ):
        raise ValueError("加回偏移后观测值与输入不一致，不能比较 MAE")
    return raw


def errors(y, mask, predictions):
    """分别统计总体、MCAR 和 MNAR 的误差、覆盖和共同支持误差。

    Args:
        y: 原始真值矩阵。
        mask: 0 未遮蔽、1 MCAR、2 MNAR。
        predictions: 各方法在原始尺度上的预测矩阵。
    """
    if not y.index.equals(mask.index) or not y.columns.equals(mask.columns):
        raise ValueError("真值与掩码顺序不一致")
    held = mask.to_numpy() != 0
    truth = y.to_numpy()[held]
    codes = mask.to_numpy()[held]
    if not np.isfinite(truth).all() or not np.isin(codes, [1, 2]).all():
        raise ValueError("掩码只能选取有真值的观测")
    estimates = {}
    for name, frame in predictions.items():
        if not y.index.equals(frame.index) or not y.columns.equals(frame.columns):
            raise ValueError(f"{name} 的预测矩阵顺序不一致")
        estimates[name] = frame.to_numpy()[held]
    shared = np.logical_and.reduce([np.isfinite(v) for v in estimates.values()])
    rows = []
    for label, group in [
        ("ALL", codes > 0),
        ("MCAR", codes == 1),
        ("MNAR", codes == 2),
    ]:
        total = int(group.sum())
        common = shared & group
        for name, values in estimates.items():
            ok = group & np.isfinite(values)
            delta = np.abs(values - truth)
            rows.append(
                dict(
                    model=name,
                    mechanism=label,
                    masked=total,
                    predicted=int(ok.sum()),
                    coverage=ok.sum() / total if total else None,
                    mae=delta[ok].mean() if ok.any() else None,
                    common_n=int(common.sum()),
                    mae_common=delta[common].mean() if common.any() else None,
                )
            )
    return pd.DataFrame(rows)


def _asw(points, labels):
    """以欧氏距离计算平均轮廓宽度。无有效分组时返回空值。"""
    if 1 < labels.nunique() < len(points) and labels.notna().all():
        return float(silhouette_score(points, labels, metric="euclidean"))
    return None


def structure(imputed, meta, has_biogrp):
    """在共同完整蛋白的前两个主成分上比较研究进样的结构。

    Args:
        imputed: 各算法的校正后插补矩阵。
        meta: 进样元数据。
        has_biogrp: 真实生物分组是否已知，未知时只计算板号 ASW。
    """
    study = meta.loc[meta.role.eq("study")]
    complete = None
    for frame in imputed.values():
        if not frame.index.equals(meta.index):
            raise ValueError("ASW 的进样顺序不一致")
        ok = np.isfinite(frame.loc[study.index]).all()
        if complete is not None and not complete.index.equals(ok.index):
            raise ValueError("ASW 的蛋白顺序不一致")
        complete = ok if complete is None else complete & ok
    rows = []
    for name, frame in imputed.items():
        row = dict(
            model=name,
            study_runs=len(study),
            common_proteins=int(complete.sum()),
            asw=None,
            plate_asw=None,
            asw_note="",
        )
        if complete.sum() < 2 or len(study) < 3:
            row["asw_note"] = "共同完整蛋白或研究进样不足"
        else:
            scores, _ = pca(frame.loc[study.index, complete], study)
            if scores is None:
                row["asw_note"] = "矩阵无变异"
            else:
                xy = scores[["PC1", "PC2"]]
                row["plate_asw"] = _asw(xy, study.plate)
                if has_biogrp:
                    row["asw"] = _asw(xy, study.biological_group)
                    if row["asw"] is None:
                        row["asw_note"] = "分组数量不足或每个进样自成一组"
                else:
                    row["asw_note"] = "生物分组未知"
        rows.append(row)
    return pd.DataFrame(rows)
