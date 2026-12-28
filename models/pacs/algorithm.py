"""PACS 分阶段实验入口，保留 2.6.6rc1 参考算法供回归核对。"""
import warnings

import numpy as np
import pandas as pd

from . import prediction
from .joint_gmf import ModuleGMF, feature_basis
from .joint_update import refine
from .routine_qc_calibration import correct, qc_folds


def align_helps(helps, runs):
    """识别 HELPS 方向，统一返回进样 × 重标肽段矩阵。

    Args:
        helps: 重标肽段 × 进样原表，或预处理后的转置表，均为 log2。
        runs: 蛋白表的进样编号。
    """
    if helps is None or not helps.index.is_unique or not helps.columns.is_unique:
        raise ValueError("需要行列编号唯一的 HELPS 矩阵")
    samples_in_columns = set(helps.columns) == set(runs)
    samples_in_rows = set(helps.index) == set(runs)
    if samples_in_columns == samples_in_rows:
        raise ValueError("HELPS 必须恰有一个轴与蛋白表的进样编号匹配")
    return (helps.T if samples_in_columns else helps).loc[runs]


def _inputs(y, meta, helps):
    """校验 log2 输入及运行身份。

    Args:
        y: 进样 × 蛋白表。
        meta: 运行元数据。
        helps: 两种方向之一的重标肽段表。
    """
    helps = align_helps(helps, y.index)
    if not y.index.is_unique or not y.columns.is_unique or not helps.columns.is_unique:
        raise ValueError("运行、蛋白和 HELP 编号必须唯一")
    for table in (meta, helps):
        if not table.index.is_unique or set(table.index) != set(y.index):
            raise ValueError("蛋白、元数据和 HELP 的运行编号必须一致")
    if len(y.columns.intersection(helps.columns)):
        raise ValueError("蛋白和 HELP 编号不能重叠")
    meta = meta.loc[y.index].copy()
    helps = helps.astype(float)
    y = y.astype(float)
    for key in ("role", "plate", "material_id"):
        if meta[key].isna().any() or meta[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"{key} 不能为空")
        meta[key] = meta[key].astype(str)
    meta["role"] = meta.role.str.strip().str.lower().replace({"qc": "calibration", "pooled_qc": "calibration"})
    meta["spike_log2"] = pd.to_numeric(meta.get("spike_log2", 0.0))
    if not np.isfinite(meta.spike_log2).all() or np.isinf(y).any().any() or np.isinf(helps).any().any():
        raise ValueError("加标量必须有限，强度不能包含无穷值")
    study = meta.role.eq("study").to_numpy()
    if not study.any() or not meta.role.isin(["study", "calibration", "evaluation"]).all():
        raise ValueError("需要 Study，角色仅支持 study、calibration、qc、pooled_qc 和 evaluation")
    if y.loc[study].isna().all(axis=1).any():
        raise ValueError("Study 存在整行缺失")
    return y, meta, helps, study


def fit(y, meta, helps, features=None, seed=183, impute=False, basic=False, *, rank="auto", diagnostics=None, variant="normalization-only", conditional=False, qc_policy=None, adjust_coverage=False, research=False):
    """先用 HELPS 归一化，再对原始观测联合拟合技术增量和生物信号。

    Args:
        y: 进样 × 蛋白的 log2 丰度表。
        meta: 运行信息，重复测量共享 material_id，单次测量使用独立编号。
        helps: log2 重标肽段 × 进样表，也接受已对齐的转置表。
        features: 可选的蛋白协变量表。
        seed: QC 交叉拟合种子。
        impute: 是否插补 Study 缺失位置。
        basic: 仅运行 HELPS 归一化。
        rank: 自动选秩使用 auto，正整数用于复现实验。
        variant: 原版或研究版 HELPS 特征方案。
        qc_policy: 可选固定或自适应 QC 权重，显式设置时固定 Δβ 岭惩罚为 32。
        research: 开启随机漏检收缩，单次测量另分离与板重合的预测分量。
        adjust_coverage: 仅用于单次测量，在联合拟合后调整组内检出率关联。
        conditional: 是否对 Study 缺失预测进行检出概率修正。
        diagnostics: 可选字典，接收完整技术偏移、设计矩阵与系数。
    """
    from .joint_design import fit_joint

    if basic and impute:
        raise ValueError("仅归一化时不能插补")
    if basic:
        meta = meta.assign(plate="all")
    y, meta, helps, study = _inputs(y, meta, helps)
    calibration = None
    if variant == "normalization-only":
        baseline, initial, selected, _ = correct(y, helps, meta, seed)
    else:
        from .adaptive import calibrate
        initial, frame, outside = calibrate(y, helps, meta, seed, variant, diagnostics)
        baseline, selected = y - initial, variant
        calibration = frame, outside
    if basic:
        return baseline, None, baseline
    def refit(candidate):
        """按指定候选秩拟合本轮全部可见数据。"""
        return fit_joint(y, meta, helps, features, initial, selected, seed, candidate, diagnostics,
                         calibration=calibration, qc_policy=qc_policy)

    if rank == "auto":
        from .rank_selection import choose_rank, refit_rank

        def predict(train, candidate):
            """固定只依赖 QC 的初始校准，遮蔽后重新拟合全部联合项。"""
            offsets, estimates = fit_joint(train, meta, helps, features, initial, selected, seed,
                                           candidate, None, calibration=calibration, qc_policy=qc_policy)
            return estimates + offsets

        scores = choose_rank(y, meta, seed, predict)
        technical, prediction = refit_rank(scores, refit)
        if diagnostics is not None:
            diagnostics["rank_selection"] = scores
    else:
        technical, prediction = refit(rank)
    if research and adjust_coverage:
        from .separation import plate_component
        ids = prediction.columns[prediction.notna().all()]
        component, stats = plate_component(prediction.loc[study, ids], meta.loc[study])
        technical.loc[study, ids] += component
        prediction.loc[study, ids] -= component
        if diagnostics is not None:
            diagnostics["plate_component"] = component
            diagnostics["separation"] = pd.DataFrame([stats])
    corrected = y - technical
    if conditional and impute:
        from .detection import adjust
        prediction = adjust(y, prediction, technical, study, diagnostics, temper=research)
    if adjust_coverage:
        from .coverage import coverage_offset
        delta = coverage_offset(corrected.loc[study], meta.loc[study])
        corrected.loc[study] -= delta
        prediction.loc[study] -= delta
        technical.loc[study] += delta
        if diagnostics is not None:
            diagnostics["coverage_offsets"] = delta
            diagnostics["technical_offsets"] = technical
            if "joint_prediction" in diagnostics:
                diagnostics["joint_prediction"] -= delta
    filled = corrected.loc[study].fillna(prediction.loc[study]) if impute else None
    return corrected, filled, baseline


def fit_sam(y, meta, helps, features=None, seed=183, impute=False, basic=False):
    """复现 SAM 2.6.6rc1 默认路径，供旧实验回归核对。

    Args:
        y: 行为运行、列为蛋白的 log2 丰度表，缺失记为 NaN。
        meta: 按运行编号索引，需 role、material_id、plate。固定加标可省略 spike_log2。
            同一材料的技术重复共享编号，单次材料各用独立编号。
        helps: 行为运行、列为 HELP 肽的 log2 强度表。
        features: 可选的蛋白协变量，索引与蛋白编号匹配。
        seed: QC、选秩及重复材料分折的随机种子。
        impute: 是否插补有观测支持的 Study 缺失值。
        basic: 是否仅做 QC 校正，跳过 GMF。

    Returns:
        最终校正观测表、可选的 Study 插补表、固定 QC 校正表。
    """
    if basic and impute:
        raise ValueError("仅 QC 校正时不能插补")
    y, meta, helps, study = _inputs(y, meta, helps)
    baseline, initial, selected, _ = correct(y, helps, meta, seed, helps_only=False)
    if basic:
        return baseline, None, baseline

    values = y.loc[study].to_numpy()
    if min(values.shape) < 3:
        raise ValueError("联合拟合至少需要 3 次 Study 运行和 3 个蛋白")
    qc, folds = qc_folds(y, helps, meta, seed)
    base = initial.to_numpy()
    offset = base[study]
    sigma = np.full(y.shape[1], 0.45)
    if features is None:
        features = pd.DataFrame(index=y.columns)
    basis, _ = feature_basis(features, y.columns)
    # 生物分组不进入技术拟合；材料编号只描述真实重复关系。
    learning = meta.drop(columns="biological_group", errors="ignore")

    def fixed(data, rank):
        model = ModuleGMF(rank, iterations=500).fit(data, offset, basis, sigma)
        if not model.converged and any(key in model.message.upper() for key in ("ITERATION", "LIMIT")):
            model = ModuleGMF(rank, iterations=1500).fit(data, offset, basis, sigma, warm=model)
        if not model.converged or not np.isfinite(model.mean()).all():
            raise RuntimeError(f"固定偏移 GMF 拟合失败，{model.message}")
        return model

    def joint(data, model):
        masked = y.copy()
        masked.loc[study] = data
        return refine(masked, helps, learning, qc, folds, selected, base, model, basis, seed)

    def choose(data, split):
        masks = [prediction.repair_mask(data, prediction.mask_values(data, split + j, j == 1), 2)
                 for j in range(2)]
        candidates = []
        for rank in (1, 2, 4, 8):
            if rank > min(data.shape):
                continue
            errors = []
            try:
                for mask in masks:
                    if mask.any():
                        train = data.copy()
                        train[mask] = np.nan
                        model = fixed(train, rank)
                        errors.append(prediction.rmse(data, model.mean() + offset, mask))
            except RuntimeError as exc:
                warnings.warn(str(exc), RuntimeWarning)
                continue
            if errors and np.isfinite(errors).all():
                candidates.append((np.mean(errors), rank))
        for _, rank in sorted(candidates):
            try:
                return fixed(data, rank)
            except RuntimeError as exc:
                warnings.warn(str(exc), RuntimeWarning)
        raise RuntimeError("无可用的 GMF 秩，请检查 Study 观测覆盖率或仅运行 QC 校正")

    frozen = choose(values, seed + 50)
    model, technical = joint(values, frozen)
    normalized = y - technical
    filled = None
    if impute:
        def study_joint(data, model):
            fitted, offsets = joint(data, model)
            return fitted, offsets[study]

        filled = prediction.impute_study(values, learning.loc[study], seed, offset, technical[study],
                                         frozen, model, fixed, study_joint, choose)
        filled = pd.DataFrame(filled, index=y.index[study], columns=y.columns)
    return normalized, filled, baseline
