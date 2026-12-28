"""固定预处理肽段集，在未参与拟合的板上评估归一化。"""
import pandas as pd

from models.pacs.adapter import align_helps, predict_qc
from .scoring import linear_cv_pct


def validate_plates(y, meta, helps, methods, seed, folder):
    """外层逐板留出 QC，内层按材料三折重新选择特征、估计权重和 β。

    Args:
        y: 原始进样 × 蛋白 log2 丰度表。
        meta: 与进样同序的角色、材料和板信息。
        helps: 重标肽 × 进样或已转置的 log2 表。
        methods: 待评估的 HELPS 归一化方法列表。
        seed: 内层分折种子。
        folder: 验证明细输出目录。
    """
    qc = meta.loc[meta.role.eq("calibration")].copy()
    if qc.plate.nunique() < 2:
        raise ValueError("留板验证至少需要两个有 QC 的板")
    qc["spike_log2"] = pd.to_numeric(qc.get("spike_log2", 0.))
    h = align_helps(helps, y.index).loc[qc.index]
    raw = y.loc[qc.index]
    complete = raw.columns[raw.notna().all()]
    if complete.empty:
        raise ValueError("没有全 QC 完整蛋白，无法评估留板 CV")
    rows, choices = [], []
    for method in methods:
        held = raw.copy()
        for plate in qc.plate.unique():
            test = qc.plate.eq(plate)
            split = qc.copy()
            split.loc[test, "role"] = "evaluation"
            result, selected = predict_qc(raw, h, split, seed, method)
            held.loc[test] = result.loc[test]
            choices.append(dict(method=method, plate=plate, selected=selected, qc=int(test.sum())))
        rows.append(dict(method=method, qc=len(qc), proteins=len(complete),
                         heldout_qc_cv_pct=linear_cv_pct(held[complete]).median()))
        held.to_csv(folder / f"{method}_heldout.csv")
    pd.DataFrame(choices).to_csv(folder / "folds.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / "heldout.csv", index=False)
