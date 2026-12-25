"""在可比较的观测位置统计质量，不把不同受试者的差异当作技术波动。"""
import numpy as np
import pandas as pd


def _cv(log):
    """按蛋白计算线性尺度样本标准差与均值的百分比。"""
    linear = np.exp2(log)
    return 100 * linear.std(ddof=1) / linear.mean()


def repeat_cv(y, meta):
    """对每个材料的同板进样先取 log2 均值，再比较不同板。

    Args:
        y: 进样为行的 log2 观测矩阵。
        meta: 同序元数据，material_id 必须表示同一材料。
    """
    study = meta.loc[meta.role.eq("study")]
    by_plate = y.loc[study.index].groupby([study.material_id, study.plate]).mean()
    records = []
    for material, block in by_plate.groupby(level=0):
        if len(block) < 2:
            continue
        cv = _cv(block.dropna(axis=1)).dropna()
        records.append((material, len(block), len(cv), cv.median()))
    return pd.DataFrame(records, columns=["material_id", "plates", "proteins", "cv_pct"])


def _number(value):
    return float(value) if np.isfinite(value) else None


def summarize(y, meta, *, repeat=True, observed=None):
    """返回阶段汇总，CV 始终排除新插补位置。

    Args:
        y: 进样 × 蛋白矩阵。
        meta: 同序进样元数据。
        repeat: 是否评估跨板重复材料。
        observed: 筛选阶段的观测布尔矩阵。
    """
    raw = y if observed is None else y.where(observed)
    qc = raw.loc[meta.role.eq("calibration")].dropna(axis=1)
    study = y.loc[meta.role.eq("study")]
    repeats = repeat_cv(raw, meta).cv_pct.dropna() if repeat else pd.Series(dtype=float)
    missing = int(study.isna().sum().sum())
    return dict(proteins=y.shape[1], runs=len(y), complete_qc=qc.shape[1],
                median_qc_cv_pct=_number(_cv(qc).median()),
                median_study_cv_pct=_number(repeats.median()), repeat_materials=len(repeats),
                study_missing=missing, study_missing_pct=100 * missing / study.size,
                coverage_pct=float(100 * y.notna().to_numpy().mean()),
                run_median_sd=_number(raw.median(axis=1).std()))
