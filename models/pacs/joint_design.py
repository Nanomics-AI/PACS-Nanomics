"""将 HELPS 响应增量、板号和受保护的生物分组纳入同一个 GMF。"""
import numpy as np
import pandas as pd

from .joint_gmf import ModuleGMF, feature_basis
from .joint_update import stats_for
from .routine_qc_calibration import fit_response, qc_folds


class JointConvergenceError(RuntimeError):
    """联合优化未收敛，该候选不能用于预测。"""


def sample_design(meta):
    """构建与 omicsGMF 相同的分组和板号对比，保留截距给 GMF 估计。

    Args:
        meta: 已对齐的运行信息，无分组时仅保护 QC 和 Study 的角色差异。
    """
    group = meta.get("biological_group", meta.role)
    if group.isna().any() or group.astype(str).str.strip().eq("").any():
        raise ValueError("生物分组存在空值，无分组实验请关闭 has_biogrp")
    groups = pd.get_dummies(group.astype(str), prefix="group", drop_first=True, dtype=float)
    plates = pd.get_dummies(meta.plate.astype(str), prefix="plate", drop_first=True, dtype=float)
    design = pd.concat([groups, plates], axis=1)
    design = design - design.mean()
    if np.linalg.matrix_rank(np.c_[np.ones(len(meta)), design]) != design.shape[1] + 1:
        raise ValueError("Plate 与生物分组完全混杂，无法独立估计板效应")
    return design, groups.shape[1]


def supported_proteins(y, design):
    """按当前可见观测判断每个蛋白是否还能估计全部固定效应。"""
    fixed = np.c_[np.ones(len(y)), design]
    return np.array([ok.sum() >= fixed.shape[1] + 3 and
                     np.linalg.matrix_rank(fixed[ok]) == fixed.shape[1]
                     for ok in y.notna().to_numpy().T])


def fit_joint(y, meta, helps, features, initial, selected, seed, rank, diagnostics, *, calibration=None, qc_policy=None):
    """以初始偏移为起点，联合估计分组、Plate、低秩信号和 Δβ。

    Args:
        y: 原始进样 × 蛋白 log2 丰度表。
        meta: 同序运行元数据。
        helps: 进样 × 重标肽段的 log2 强度表。
        features: 可选的蛋白理化协变量表。
        initial: 只用 HELPS 得到的初始技术偏移。
        selected: QC 选定的 HELPS 候选模型。
        seed: QC 分折种子。
        rank: 低秩因子数。
        diagnostics: 可选字典，接收模型系数及各部分偏移。
        calibration: 研究版归一化设计和覆盖不足掩码，缺省沿用原版。
        qc_policy: 消融中 fixed 固定 QC 权重，adaptive 按支持度调整，pooled 取两者几何均值。显式指定时固定岭惩罚。
    """
    design, n_group = sample_design(meta)
    # 与 R 对照使用相同的逐蛋白支持条件。支持不足时只保留第一阶段结果。
    keep = supported_proteins(y, design)
    if not 0 < rank < min(len(y), keep.sum()):
        raise ValueError("秩必须为正，且小于进样数和有完整设计支持的蛋白数")
    ids = y.columns[keep]
    basis = np.empty((len(ids), 0))
    if features is not None:
        if not features.index.is_unique or set(features.index) != set(y.columns):
            raise ValueError("蛋白协变量编号与蛋白表不一致")
        basis, _ = feature_basis(features.loc[ids], ids)

    neutral = meta.assign(plate="all")
    qc, _ = qc_folds(y, helps, neutral, seed)
    if calibration is None:
        _, outside, h = fit_response(y, helps, neutral, qc, selected, return_design=True)
        h_names = ["HELP_median"] + [f"HELP_PC{i}" for i in range(1, h.shape[1])]
    else:
        frame, outside = calibration
        h, h_names = frame.to_numpy(), list(frame.columns)
    # 初始偏移为零时仍允许从零开始联合学习响应。
    design[h_names] = h
    x = design.to_numpy()
    base = initial.loc[:, ids].to_numpy()
    target = y.loc[:, ids]

    # 组内对比同时包含板和 HELPS，避免将组内板差全部归给 Δβ。
    # 以角色区分材料，单次 Study 不提供组内差分。分组列只用于保护生物信号。
    anchor_design = x.copy()
    anchor_design[:, :n_group] = 0
    study = meta.role.eq("study").to_numpy()
    gram, cross, qc_df = stats_for(target, meta, base, anchor_design, qc & ~outside, study)
    # 沿用 SAM 的锚定权重与岭惩罚；本实验把板号也纳入组内对比。
    qc_weight, delta_ridge = 16.0, 32.0
    if qc_policy not in (None, "fixed", "adaptive", "pooled"):
        raise ValueError("未知 QC 权重策略")
    if qc_policy in ("adaptive", "pooled") or (qc_policy is None and calibration is not None):
        # QC 额外约束总量最多为 Study 观测量的一半，避免少量 QC 主导联合更新。
        n = target.loc[study].count().to_numpy()
        qc_weight = np.minimum(16., .5 * n / np.maximum(qc_df, 1))
        if qc_policy == "pooled":
            # 在对数尺度向固定锚定强度收缩一半，避免少量 Study 使权重过低。
            qc_weight = np.sqrt(16. * qc_weight)
        # 旧研究配置保留联动岭惩罚，显式消融时只改变 QC 权重。
        if qc_policy is None:
            delta_ridge = 32. * np.sqrt(qc.sum() / np.maximum(qc_df, 1))
        if diagnostics is not None:
            diagnostics["penalties"] = pd.DataFrame(dict(qc_df=qc_df, qc_weight=qc_weight,
                                                          delta_ridge=delta_ridge), index=ids)
        gram *= qc_weight[:, None, None]
        cross *= qc_weight[:, None]
        if qc_policy is None:
            delta_ridge = delta_ridge[:, None, None]
    else:
        if diagnostics is not None and qc_policy == "fixed":
            diagnostics["penalties"] = pd.DataFrame(dict(qc_df=qc_df, qc_weight=qc_weight,
                                                          delta_ridge=delta_ridge), index=ids)
        gram *= qc_weight
        cross *= qc_weight
    repeats = np.zeros(len(meta), dtype=bool)
    repeats[study] = meta.loc[study, "material_id"].duplicated(keep=False).to_numpy()
    repeats &= ~outside
    if repeats.any():
        if "biological_group" in meta and meta.loc[repeats].groupby("material_id").biological_group.nunique().gt(1).any():
            raise ValueError("同一重复材料不能对应多个生物分组")
        extra, response, _ = stats_for(target, meta, base, anchor_design, repeats, study)
        gram += extra
        cross += response
    h_start = x.shape[1] - h.shape[1]
    gram[:, h_start:, h_start:] += delta_ridge * np.eye(h.shape[1])
    model = ModuleGMF(rank, iterations=1500).fit(
        target.to_numpy(), base, basis, np.full(len(ids), 0.45), joint=(x, gram, cross.T))
    if not model.converged:
        raise JointConvergenceError(f"PACS 秩 {rank} 联合拟合未收敛，{model.message}")
    if not np.isfinite(model.delta).all() or not np.isfinite(model.mean()).all():
        raise RuntimeError(f"PACS 联合拟合失败，{model.message}")

    coefficients = pd.DataFrame(model.delta, index=design.columns, columns=ids)
    plate = x[:, n_group:h_start] @ model.delta[n_group:h_start]
    increment = h @ model.delta[h_start:]
    technical = initial.copy()
    technical.loc[:, ids] = base + plate + increment
    # 插补保留生物分组、蛋白均值和低秩信号，与观测值处于同一校正尺度。
    prediction = pd.DataFrame(np.nan, index=y.index, columns=y.columns)
    prediction.loc[:, ids] = model.mean() + x[:, :n_group] @ model.delta[:n_group]
    if diagnostics is not None:
        diagnostics.update(design=design, coefficients=coefficients,
                           delta_beta=coefficients.iloc[h_start:], technical_offsets=technical,
                           fixed_T0_offsets=initial, plate_offsets=pd.DataFrame(plate, index=y.index, columns=ids),
                           help_increment=pd.DataFrame(increment, index=y.index, columns=ids),
                           support=pd.DataFrame({"keep": keep}, index=y.columns))
    return technical, prediction
