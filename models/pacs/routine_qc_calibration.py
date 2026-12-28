"""PACS routine-qc 技术校正核心算法（精简独立版）。

沿用 PACS 2.6.6rc1 的 routine-qc 技术校正主链路。
本模块仅负责初始校正，联合更新见 joint_design.py。
1. 从 HELP 参考肽与 spike 浓度构造设计矩阵 X；
2. 同材料组内差分 + 加权岭回归拟合每个蛋白的 beta；
3. 默认从不校正、HELP 中位数与多维特征中做 QC 三折选择；
4. 把 beta 迁移到全部样本并输出技术偏移量。

本模块不依赖原 PACS 包内其他模块，仅依赖 numpy 与 pandas。
"""

import numpy as np
import pandas as pd

# 4 个候选技术响应模型，由简单到复杂
CANDIDATES = ["No correction", "HELP median", "HELP multidimensional", "HELP + plate"]

# 蛋白分块大小，避免一次性构造过大的 Gram 张量
BLOCK_SIZE = 512


def build_help_design(h, meta, train_mask, name):
    """从 HELP 参考肽构造技术响应设计矩阵。

    Args:
        h: DataFrame，shape 为 (run_id, help_id)，log2 尺度的 HELP 参考肽强度。
        meta: DataFrame，以 run_id 为索引，需含 role、material_id、plate、spike_log2 列。
        train_mask: 一维布尔数组，长度等于 len(meta)，标记参与拟合的训练 QC 行。
        name: 候选模型名，取值必须在 CANDIDATES 中；决定特征维度。

    Returns:
        X: ndarray，shape 为 (n_runs, n_features)，标准化后的设计矩阵。
        outside: 一维布尔数组，标记超出校准支持范围或 HELP 覆盖不足的样本。
        cover: 一维浮点数组，每个样本的有效 HELP 肽比例。
        groups: 列表，每个元素为该材料内训练行在 meta 中的位置索引数组。
    """
    ix = np.flatnonzero(train_mask)
    qq = meta.iloc[ix]
    # HELP 实测强度减去已知 spike 浓度，得到 log2 偏差矩阵
    a = h.to_numpy(float) - meta.spike_log2.to_numpy(float)[:, None]
    # 仅保留训练 QC 中至少 80% 样本有观测的 HELP 肽
    use = np.isfinite(a[ix]).mean(0) >= 0.8
    if not use.any():
        n_runs, n_proteins = len(meta), 0
        return np.zeros((n_runs, n_proteins)), np.ones(n_runs, bool), np.zeros(n_runs), []
    a = a[:, use]
    center = np.nanmedian(a[ix], axis=0)
    d = a - center
    cover = np.isfinite(d).mean(1)
    # 每行 HELP 偏差的中位数，刻画该样本的整体强度漂移（归一化项）
    med = np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else 0.0 for row in d])
    shape = np.nan_to_num(d - med[:, None])
    cols = [med]
    if name in ("HELP multidimensional", "HELP + plate") and shape.shape[1] > 1:
        # 取 HELP 形状残差的前 2 个主成分，刻画蛋白间的相对变形
        _, _, vt = np.linalg.svd(shape[ix], full_matrices=False)
        cols.extend((shape @ vt[: min(2, len(vt))].T).T)
    if name == "HELP + plate":
        # 仅引入由同一材料跨板连接过的 plate，保证板效应可识别
        linked = set()
        for _, g in qq.groupby("material_id"):
            if g.plate.nunique() > 1:
                linked.update(g.plate)
        cols.extend(meta.plate.eq(k).to_numpy(float) for k in sorted(linked))
    x = np.column_stack(cols)
    anchor = x[ix].mean(0)
    scale = np.maximum(x[ix].std(0), 0.15)
    x = (x - anchor) / scale
    # 支持范围外、覆盖不足或出现未见板时，不施加校正
    outside = (cover < 0.8) | ((x < x[ix].min(0) - 0.1) | (x > x[ix].max(0) + 0.1)).any(1) | (
        ~meta.plate.isin(qq.plate).to_numpy()
    )
    groups = [meta.index.get_indexer(g.index) for _, g in qq.groupby("material_id")]
    return x, outside, cover, groups


def fit_beta(y, x, cover, groups, ridge=8.0):
    """用同材料重复测量的组内差分拟合每个蛋白的技术系数。

    Args:
        y: DataFrame，shape 为 (run_id, protein_id)，log2 尺度的蛋白丰度矩阵。
        x: ndarray，shape 为 (n_runs, n_features)，标准化后的设计矩阵。
        cover: 一维浮点数组，每个样本的有效 HELP 肽比例。
        groups: 列表，每个元素为同一材料内训练行的位置索引数组。
        ridge: 正浮点数，岭回归惩罚系数，默认 8.0。

    Returns:
        beta: ndarray，shape 为 (n_proteins, n_features)，每个蛋白一条技术响应系数。
    """
    n_runs, n_proteins = y.shape
    n_features = x.shape[1]
    beta = np.zeros((n_proteins, n_features))
    for lo in range(0, n_proteins, BLOCK_SIZE):
        hi = min(n_proteins, lo + BLOCK_SIZE)
        size = hi - lo
        gram = np.zeros((size, n_features, n_features))
        rhs = np.zeros((size, n_features))
        counts = np.zeros(size)
        for ids in groups:
            ids = ids[~(cover[ids] < 0.8)]
            z = y.iloc[ids, lo:hi].to_numpy().T
            ok = np.isfinite(z)
            cnt = ok.sum(1)
            den = np.maximum(cnt, 1)
            # 只有至少 2 次有效重复观测的蛋白才贡献梯度
            w = ok * (cnt[:, None] >= 2)
            v = x[ids]
            vc = v[None, :, :] - np.einsum("pn,nd->pd", ok, v)[:, None, :] / den[:, None, None]
            rc = np.where(ok, z - np.nansum(z, 1)[:, None] / den[:, None], 0.0)
            gram += np.einsum("pn,pni,pnj->pij", w, vc, vc)
            rhs += np.einsum("pn,pni,pn->pi", w, vc, rc)
            counts += np.maximum(cnt - 1, 0)
        b = np.linalg.solve(gram + ridge * np.eye(n_features)[None, :, :], rhs[..., None])[..., 0]
        # 组内自由度不足 3 的蛋白不施加校正
        b[counts < 3] = 0
        beta[lo:hi] = b
    return beta


def fit_response(y, h, meta, train_mask, name, ridge=8.0, *, return_design=False):
    """拟合单个候选技术响应模型并迁移到全部样本。

    Args:
        y: DataFrame，shape 为 (run_id, protein_id)，log2 尺度的蛋白丰度矩阵。
        h: DataFrame，shape 为 (run_id, help_id)，log2 尺度的 HELP 参考肽强度。
        meta: DataFrame，以 run_id 为索引，需含 role、material_id、plate、spike_log2 列。
        train_mask: 一维布尔数组，标记参与拟合的训练 QC 行。
        name: 候选模型名，取值必须在 CANDIDATES 中。
        ridge: 正浮点数，岭回归惩罚系数，默认 8.0。
        return_design: True 时返回受支持的设计矩阵，"transfer" 时由重复材料限定外推范围。

    Returns:
        offset: ndarray，shape 与 y 相同，预测出的技术偏移量矩阵。
        outside: 一维布尔数组，标记不施加校正的样本；这些行 offset 全为 0。
    """
    x, outside, cover, groups = build_help_design(h, meta, train_mask, name)
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("岭惩罚必须为有限正数")
    offset = np.zeros(y.shape)
    if return_design == "transfer":
        outside = (cover < 0.8) | ~meta.plate.isin(meta.loc[train_mask, "plate"]).to_numpy()
    elif name != "No correction" and x.shape[1]:
        # 单次 Study 沿用 QC 的中心和尺度，不对自身丰度做差分。
        offset = x @ fit_beta(y, x, cover, groups, ridge).T
        offset[outside] = 0.0
    if return_design:
        return offset, outside, np.where(outside[:, None], 0.0, x)
    return offset, outside


def qc_folds(y, h, meta, seed):
    """按材料划分有效 QC，确保各板通过相同材料相连。

    Args:
        y: 运行 × 蛋白的 log2 丰度表。
        h: 同一行序的 HELP 强度表。
        meta: 含材料编号、板号和角色的元数据。
        seed: 材料内部随机分折的种子。
    """
    if not y.index.equals(h.index) or not y.index.equals(meta.index) or not y.index.is_unique:
        raise ValueError("蛋白、HELP 和元数据必须按唯一运行编号对齐")
    qc_all = meta.role.eq("calibration").to_numpy()
    eligible = h.loc[qc_all].notna().mean(0) >= 0.8
    if not eligible.any():
        raise ValueError("缺少重复 QC 或没有覆盖率达到 80% 的 HELP")
    qc = qc_all & (h.loc[:, eligible].notna().mean(1).to_numpy() >= 0.8) & y.notna().any(axis=1).to_numpy()
    counts = meta.loc[qc, "material_id"].value_counts()
    if qc.sum() < 5 or (meta.loc[qc_all, "material_id"].map(counts).fillna(0) < 3).any():
        raise ValueError("至少需要 5 次有效 QC，每种 QC 材料至少 3 次")
    plates = [set(g.plate) for _, g in meta.loc[qc].groupby("material_id")]
    connected = set(plates[0])
    while True:
        linked = connected.union(*(group for group in plates if group & connected))
        if linked == connected:
            break
        connected = linked
    if len(connected) != meta.loc[qc, "plate"].nunique():
        raise ValueError("QC 板之间缺少共享材料")
    rng = np.random.default_rng(seed)
    folds = np.full(len(meta), -1)
    for _, g in meta.loc[qc].groupby("material_id"):
        ix = meta.index.get_indexer(g.index)
        folds[rng.permutation(ix)] = np.arange(len(ix)) % 3
    return qc, folds


def select_candidate(y, h, meta, seed=183, ridge=8.0, *, candidates=CANDIDATES):
    """按 QC 组内留出误差选择技术模型。

    Args:
        y: 运行 × 蛋白的 log2 丰度表。
        h: 按运行对齐的 HELP 强度表。
        meta: 含角色、材料、板号与 spike_log2 的元数据。
        seed: 分折种子。
        ridge: 与最终拟合一致的岭惩罚。
        candidates: 允许参与交叉拟合的技术模型。
    """
    qc, folds = qc_folds(y, h, meta, seed)
    rows = []
    for fold in range(3):
        train = qc & (folds != fold)
        test = qc & (folds == fold)
        if train.sum() < 3:
            continue
        for name in candidates:
            offset, _ = fit_response(y, h, meta, train, name, ridge)
            z = y.to_numpy() - offset
            for j in np.flatnonzero(test):
                k = np.flatnonzero(train & meta.material_id.eq(meta.material_id.iloc[j]).to_numpy())
                if not len(k):
                    continue
                d = z[j] - z[k]
                valid = np.isfinite(d)
                n = int(valid.sum())
                if n:
                    rows.append((fold, meta.index[j], meta.material_id.iloc[j], name, float(np.sqrt(np.sum(np.where(valid, d * d, 0)) / n)), n))
    cv = pd.DataFrame(rows, columns=["fold", "run_id", "material_id", "model", "rmse", "matched_cells"])
    wide = cv.pivot(index=["fold", "run_id", "material_id"], columns="model", values="rmse").dropna()
    selected = "No correction"
    if wide.empty:
        raise ValueError("没有可配对的 QC 蛋白观测")
    if len(wide) >= 4:
        base = wide["No correction"]
        ratio = wide.div(base.clip(lower=1e-9), axis=0)
        ratio = ratio.mask(wide.le(1e-9) & base.le(1e-9).to_numpy()[:, None], 1.0)
        choices = [
            k for k in candidates[1:]
            if ratio[k].mean() < 0.98 and ratio[k].groupby(level="material_id").mean().max() <= 1.05
        ]
        if choices:
            selected = min(choices, key=lambda k: ratio[k].mean())
    return selected, cv


def correct(y, h, meta, seed=183, ridge=8.0, *, helps_only=True):
    """routine-qc 技术校正主入口。

    Args:
        y: DataFrame，shape 为 (run_id, protein_id)，log2 尺度的蛋白丰度矩阵。
        h: DataFrame，shape 为 (run_id, help_id)，log2 尺度的 HELP 参考肽强度。
        meta: DataFrame，以 run_id 为索引，需含 role、material_id、plate、spike_log2 列。
        seed: 整数，QC 交叉拟合折分配随机种子，默认 183。
        ridge: 正浮点数，岭回归惩罚系数，默认 8.0。
        helps_only: 默认禁止板效应，复现原版 SAM 时才允许板候选。

    Returns:
        normalized: DataFrame，shape 与 y 相同，减去技术偏移后的 log2 蛋白丰度。
        offset: DataFrame，shape 与 y 相同，最终技术偏移量。
        selected: 字符串，交叉拟合选中的候选模型名。
        cv: DataFrame，交叉拟合明细表。
    """
    if helps_only:
        # 移除真实板号，连覆盖范围判断和分折校验也不依赖 Plate。
        meta = meta.assign(plate="all")
    candidates = CANDIDATES[:-1] if helps_only else CANDIDATES
    selected, cv = select_candidate(y, h, meta, seed, ridge, candidates=candidates)
    qc, _ = qc_folds(y, h, meta, seed)
    offset_array, _ = fit_response(y, h, meta, qc, selected, ridge)
    offset = pd.DataFrame(offset_array, index=y.index, columns=y.columns)
    return y - offset, offset, selected, cv
