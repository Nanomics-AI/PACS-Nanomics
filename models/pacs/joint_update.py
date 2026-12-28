"""按QC配对误差选择联合技术增量。"""
import warnings

import numpy as np

from .joint_gmf import ModuleGMF
from .repeat_latent import repeat_latent
from .routine_qc_calibration import fit_response
from .study_transfer import transfer


def stats_for(y, m, b, x, train, st):
    """对扣除初始偏移的QC残差做材料内中心化。

    Args:
        y: 蛋白丰度表。
        m: 运行元数据。
        b: 初始偏移。
        x: 技术设计矩阵。
        train: 训练QC掩码。
        st: Study掩码。
    """
    (p, d) = (y.shape[1], x.shape[1])
    G = np.zeros((p, d, d))
    R = np.zeros((p, d))
    count = np.zeros(p)
    groups = [m.index.get_indexer(q.index) for (_, q) in m.loc[train].groupby('material_id')]
    Y = y.to_numpy()
    for lo in range(0, p, 512):
        hi = min(p, lo + 512)
        for ix in groups:
            z = (Y[ix, lo:hi] - b[ix, lo:hi]).T
            v = x[ix]
            ok = np.isfinite(z)
            cnt = ok.sum(1)
            den = np.maximum(cnt, 1)
            vc = v[None, :, :] - np.einsum('pn,nd->pd', ok, v)[:, None, :] / den[:, None, None]
            rc = np.where(ok, z - np.nansum(z, 1)[:, None] / den[:, None], 0.0)
            w = ok * (cnt[:, None] >= 2)
            G[lo:hi] += np.einsum('pn,pni,pnj->pij', w, vc, vc)
            R[lo:hi] += np.einsum('pn,pni,pn->pi', w, vc, rc)
            count[lo:hi] += np.maximum(cnt - 1, 0)
    count[(np.trace(G, axis1=1, axis2=2) <= 1e-08) | (np.isfinite(y.to_numpy()[st]).sum(0) < 3)] = 0
    return (G, R, count)


MIXES = np.array([(0, 0), (0.5, 0), (1, 0), (1, 0.5), (1, 1)])


def mixtures(c, d):
    """按预设权重组合技术增量。

    Args:
        c: QC残差增量。
        d: 联合增量。
    """
    return [a * c + b * (d - c) for (a, b) in MIXES]


def protein_errors(y, m, tr, te, b, incs):
    """逐蛋白积累留出QC与同材料训练QC的配对误差。

    Args:
        y: 蛋白丰度表。
        m: 运行元数据。
        tr: 训练掩码。
        te: 留出掩码。
        b: 初始偏移。
        incs: 各候选偏移增量。
    """
    Y = y.to_numpy()
    plates = m.plate.to_numpy()
    mats = m.material_id.to_numpy()
    p = Y.shape[1]
    out = {}
    for i in np.flatnonzero(te):
        for j in np.flatnonzero(tr & (mats == mats[i])):
            if i == j:
                continue
            key = (str(mats[i]), 'within' if plates[i] == plates[j] else 'cross')
            if key not in out:
                out[key] = (np.zeros((len(MIXES), p)), np.zeros(p, int))
            (e, n) = out[key]
            v = Y[i] - Y[j] - (b[i] - b[j])
            ok = np.isfinite(v)
            n += ok
            for (k, d) in enumerate(incs):
                e[k] += np.where(ok, (v - d[i] + d[j]) ** 2, 0.0)
    return out


def select_proteins(folds, p, multi, joint_available=True):
    """逐蛋白选择固定偏移、QC残差或联合增量。

    Args:
        folds: 各折配对误差。
        p: 蛋白数。
        multi: 是否有多个板。
        joint_available: 联合拟合是否成功。
    """
    s = np.zeros((len(MIXES), p))
    n = np.zeros(p, int)
    valid = np.ones_like(s, bool)
    support = np.zeros(p, int)
    for f in folds:
        support += sum((v[1] for v in f.values()), np.zeros(p, int)) >= 2
    for scope in ['within', 'cross'] if multi else ['within']:
        parts = [v for f in folds for (k, v) in f.items() if k[1] == scope]
        es = sum((v[0] for v in parts), np.zeros_like(s))
        ns = sum((v[1] for v in parts), np.zeros_like(n))
        s += es
        n += ns
        valid[1:] &= (ns >= 4)[None, :] & (es[1:] <= es[0] + 1e-12)
    for mat in {k[0] for f in folds for k in f}:
        parts = [v for f in folds for (k, v) in f.items() if k[0] == mat]
        es = sum((v[0] for v in parts), np.zeros_like(s))
        ns = sum((v[1] for v in parts), np.zeros_like(n))
        valid[1:] &= (ns < 4)[None, :] | (es[1:] <= 1.05 ** 2 * es[0] + 1e-12)
    valid[1:] &= (support >= 2)[None, :] & (s[1:] < 0.99 ** 2 * s[0]) & (s[0] > 1e-12)
    if not joint_available:
        valid[3:] = False
    scores = np.where(valid, s, np.inf)
    q = np.argmin(scores[:3], axis=0)
    j = np.argmin(scores[3:], axis=0) + 3
    idx = np.arange(p)
    pick = np.where(scores[j, idx] < 0.995 ** 2 * scores[q, idx], j, q)
    return (pick, np.sqrt(np.divide(s, n[None, :], out=np.full_like(s, np.nan), where=n[None, :] > 0)), support, n)


def refine(y, h, meta, qc, folds, selected, base, fixed, features, seed):
    """用 QC 约束联合更新，再检查跨板重复材料是否支持进一步校正。

    Args:
        y: 全部运行的 log2 蛋白表，内部遮蔽位置为 NaN。
        h: 已对齐的 log2 HELP 表。
        meta: 含 role、material_id、plate、spike_log2 的运行信息。
        qc: 有效 QC 掩码。
        folds: QC 所属的交叉拟合折。
        selected: QC 初始响应模型。
        base: 所有运行的初始偏移 T0。
        fixed: 固定 T0 拟合的 Study GMF。
        features: 蛋白协变量正交基。
        seed: 重复材料分折种子。
    """
    study = meta.role.eq("study").to_numpy()
    values = y.loc[study].to_numpy(float)
    sigma = np.full(values.shape[1], 0.45)

    def refit(offset, technical=None):
        model = ModuleGMF(fixed.rank, iterations=1500).fit(
            values, offset[study], features, sigma, technical=technical)
        if not model.converged or not np.isfinite(model.mean()).all() or not np.isfinite(model.delta).all():
            raise RuntimeError(f"GMF 未收敛，{model.message}")
        return model

    def candidate(train):
        initial, outside, x = fit_response(y, h, meta, train, selected, return_design=True)
        stats = stats_for(y, meta, initial, x, train & ~outside, study)
        gram, rhs, count = stats
        if not x.shape[1] or not (count >= 3).any():
            raise RuntimeError("联合更新缺少有效 QC 对比或 Study 观测")
        anchor, ridge = 16.0, 32.0
        beta = np.linalg.solve(anchor * gram + ridge * np.eye(x.shape[1]), (anchor * rhs)[..., None])[..., 0]
        beta[count < 3] = 0
        residual = x @ beta.T
        try:
            model = refit(initial, (x[study], stats, anchor, ridge))
        except RuntimeError as exc:
            warnings.warn(f"仅保留 QC 残差候选，{exc}", RuntimeWarning)
            return initial, residual, residual, count, False

        # 联合增量仅保留 QC 可识别的方向，并限制相对 QC 残差的变化幅度。
        eigenvalues, vectors = np.linalg.eigh(gram)
        keep = eigenvalues > np.maximum(eigenvalues[:, -1:] * 1e-6, 1e-8)
        projected = np.einsum("pji,pj->pi", vectors, model.delta.T) * keep
        joint = x @ np.einsum("pij,pj->pi", vectors, projected).T
        rms = np.sqrt(np.mean(residual[study] ** 2, axis=0))
        change = np.sqrt(np.mean((joint[study] - residual[study]) ** 2, axis=0))
        weight = np.minimum(1.0, 0.5 * rms / np.maximum(change, 1e-12))
        return initial, residual, residual + (joint - residual) * weight, count, True

    model, offset = fixed, base
    errors = []
    available = True
    try:
        for fold in range(3):
            train, test = qc & (folds != fold), qc & (folds == fold)
            initial, residual, joint, _, success = candidate(train)
            available &= success
            errors.append(protein_errors(y, meta, train, test, initial, mixtures(residual, joint)))
        initial, residual, joint, count, success = candidate(qc)
        pick, _, _, _ = select_proteins(errors, y.shape[1], meta.loc[qc, "plate"].nunique() > 1,
                                         available and success)
        pick[count < 3] = 0
        weights = MIXES[pick]
        increment = residual * weights[:, 0] + (joint - residual) * weights[:, 1]
        if np.sqrt(np.mean(increment[study] ** 2)) > 1e-6:
            model, offset = refit(initial + increment), initial + increment
    except RuntimeError as exc:
        warnings.warn(f"保留固定 QC 偏移，{exc}", RuntimeWarning)

    # 沿用原版 guarded 策略。迁移启动后以固定 T0 为比较基准。
    moved, audit = transfer(y, h, meta, qc, study, base, fit_response, seed)
    combined = offset.copy()
    if audit["attempted"]:
        combined[study] = moved[study]
    combined, _ = repeat_latent(y, meta, base, combined, audit, seed)
    if np.array_equal(combined[study], offset[study]):
        return model, combined
    if np.array_equal(combined[study], base[study]):
        return fixed, combined
    try:
        return refit(combined), combined
    except RuntimeError as exc:
        warnings.warn(f"重复材料更新失败，保留原联合结果，{exc}", RuntimeWarning)
        return model, offset

