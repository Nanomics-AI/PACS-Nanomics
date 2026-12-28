"""质量指标、重复材料统计和插补效果评估。"""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from metrics.pca import pca


def get_cv_log(values, base=2):
    """根据对数标准差估算原尺度上的对数正态 CV，返回比例。

    Args:
        values: 对数丰度向量，或按列统计的进样 × 蛋白数据框。
        base: 对数底数。
    """
    std = values.std(axis=0, ddof=1) if isinstance(values, pd.DataFrame) else np.std(values, ddof=1)
    return np.sqrt(np.expm1((std * np.log(base)) ** 2))


def linear_cv_pct(log):
    """计算阶段汇总所用的线性尺度样本 CV 百分比。

    Args:
        log: 进样 × 蛋白的 log2 丰度矩阵。
    """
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
        cv = linear_cv_pct(block.dropna(axis=1)).dropna()
        records.append((material, len(block), len(cv), cv.median()))
    return pd.DataFrame(
        records, columns=["material_id", "plates", "proteins", "cv_pct"]
    )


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
    qc_cv = linear_cv_pct(qc).dropna()
    qc_bounds = qc_cv.quantile([.25, .75])
    study_bounds = repeats.quantile([.25, .75])
    missing = int(study.isna().sum().sum())
    return dict(
        proteins=y.shape[1],
        runs=len(y),
        complete_qc=qc.shape[1],
        median_qc_cv_pct=_number(qc_cv.median()),
        q25_qc_cv_pct=_number(qc_bounds.iloc[0]),
        q75_qc_cv_pct=_number(qc_bounds.iloc[1]),
        median_study_cv_pct=_number(repeats.median()),
        q25_study_cv_pct=_number(study_bounds.iloc[0]),
        q75_study_cv_pct=_number(study_bounds.iloc[1]),
        repeat_materials=len(repeats),
        study_missing=missing,
        study_missing_pct=100 * missing / study.size,
        coverage_pct=float(100 * y.notna().to_numpy().mean()),
        run_median_sd=_number(raw.median(axis=1).std()),
    )


def coverage(before, after, meta):
    """统计原始研究样本缺失位的填补数量和分布。

    Args:
        before: 插补前的 log2 矩阵。
        after: 同尺度插补结果。
        meta: 同序元数据。
    Returns:
        返回覆盖率字典
    """
    study = meta.role.eq("study")
    missing = before.loc[study].isna()
    values = after.loc[study].to_numpy()[missing.to_numpy()]
    filled = values[np.isfinite(values)]
    return dict(
        filled=len(filled),
        fill_pct=100 * len(filled) / len(values) if len(values) else None,
        filled_median_log2=float(np.median(filled)) if len(filled) else None,
    )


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


def feature_correlations(data, covariate, *, data_type="continuous", min_samples=3, seed=None):
    """按特征的有效观测计算相关系数，支持组内有效位置的随机对照。

    Args:
        data: 进样 × 特征矩阵。
        covariate: 与进样同序的协变量。
        data_type: continuous 为 Pearson，ordinal 为 Spearman，nominal 为二分类点二列相关。
        min_samples: 每个特征的最少有效观测数。
        seed: 指定后在各特征的有效观测内打乱协变量。
    """
    if not data.index.equals(covariate.index):
        raise ValueError("协变量与矩阵进样顺序不一致")
    if data_type == "nominal":
        if covariate.nunique() != 2:
            raise ValueError("点二列相关要求恰好两个类别")
        x = covariate.eq(covariate.dropna().iloc[0]).astype(float).where(covariate.notna())
    elif data_type in ("continuous", "ordinal"):
        x = pd.to_numeric(covariate)
    else:
        raise ValueError(f"不支持的协变量类型 {data_type}")
    rng = np.random.default_rng(seed)
    result = {}
    for name, values in data.items():
        valid = x.notna() & values.notna()
        a, b = x[valid], values[valid]
        if len(a) < min_samples or a.nunique() < 2 or b.nunique() < 2:
            continue
        if data_type == "ordinal":
            a, b = a.rank(), b.rank()
        result[name] = np.corrcoef(rng.permutation(a) if seed is not None else a, b)[0, 1]
    return pd.Series(result, dtype=float)


def prediction_bias(y, mask, raw):
    """计算共同预测位置的有符号误差，区分系统性高估和低估。

    Args:
        y: 原始 log2 丰度。
        mask: 已知真值上的人工遮蔽编码。
        raw: 各方法还原至原始尺度的预测矩阵。
    """
    shared = np.logical_and.reduce([np.isfinite(t.to_numpy()) for t in raw.values()])
    rows = []
    for code, label in [(1, "MCAR"), (2, "MNAR")]:
        cells = shared & (mask.to_numpy() == code)
        if not cells.any():
            continue
        for model, values in raw.items():
            residual = values.to_numpy()[cells] - y.to_numpy()[cells]
            rows.append(dict(model=model, mechanism=label, common_n=len(residual),
                             mean_error=residual.mean(), median_error=np.median(residual),
                             overestimate_fraction=(residual > 0).mean(), mae=np.abs(residual).mean()))
    return rows


def stage_cv(stages):
    """分别计算相对上一步和筛选后基线的降幅，负数表示 CV 上升。"""
    rows = []
    for label, key in (("QC", "median_qc_cv_pct"), ("Study", "median_study_cv_pct")):
        baseline = stages.at["filtered", key]
        if pd.isna(baseline):
            continue
        previous = {}
        for name, value in stages[key].items():
            if name == "filtered":
                continue
            method, stage = name.split("/")
            before = previous.get(method, baseline)
            bounds = {}
            for q in ("q25", "q75"):
                column = key.replace("median", q)
                if column in stages:
                    bounds["raw_" + q] = stages.at["filtered", column] / 100
                    bounds[q] = stages.at[name, column] / 100
            rows.append(dict(group=label, method=method, stage=stage, raw_cv=baseline / 100,
                             median_cv=value / 100, **bounds,
                             step_reduction_pct=100 * (before-value) / before if before else np.nan,
                             total_reduction_pct=100 * (baseline-value) / baseline if baseline else np.nan))
            previous[method] = value
    return pd.DataFrame(rows)
