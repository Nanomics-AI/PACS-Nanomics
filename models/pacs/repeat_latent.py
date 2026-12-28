"""仅用于同材料重复测量的潜在残差校正。"""
import numpy as np
from .study_transfer import _metric, _score, _passes


CONFIGS = [('fixed', 0, 0.0)] + [(src, rank, w) for src in ('raw', 'residual') for rank in (1, 2, 4, 8) for w in (0.5, 1.0)]


def _center(A, ids):
    """仅在同一材料内消去基线。

    Args:
        A: 丰度矩阵。
        ids: 同材料行号。
    """
    v = A[ids]
    ok = np.isfinite(v)
    n = ok.sum(0)
    mu = np.divide(np.nansum(v, 0), n, out=np.zeros(v.shape[1]), where=n > 0)
    return np.where(ok & (n >= 2)[None, :], v - mu, np.nan)


def _loadings(res, groups, train, maxrank):
    """仅用训练材料估计蛋白载荷。

    Args:
        res: 分材料残差。
        groups: 材料行号映射。
        train: 训练材料编号。
        maxrank: 最大秩。
    """
    A = np.concatenate([res[k] for k in train], axis=0)
    nmat = sum((np.isfinite(res[k]).sum(0) >= 2 for k in train))
    eligible = nmat >= 3
    Z = np.nan_to_num(A, nan=0.0)
    Z[:, ~eligible] = 0
    if Z.shape[0] > 200:
        from sklearn.utils.extmath import randomized_svd
        (_, sv, vt) = randomized_svd(Z, n_components=min(maxrank, min(Z.shape)), n_iter=7, random_state=183)
        keep = sv > max(1e-05, sv[0] * 0.0001)
        return (vt[keep].T, eligible)
    G = Z @ Z.T
    (ev, V) = np.linalg.eigh(G)
    keep = np.flatnonzero(ev > max(1e-10, ev[-1] * 1e-08))[-maxrank:][::-1]
    if not len(keep):
        return (np.zeros((A.shape[1], 0)), eligible)
    L = Z.T @ V[:, keep] / np.sqrt(ev[keep])[None, :]
    return (L, eligible)


def _predict(res, loading, eligible, folds, rank):
    """用其他蛋白估计当前蛋白的潜在技术残差。

    Args:
        res: 组内残差。
        loading: 蛋白载荷。
        eligible: 有效蛋白掩码。
        folds: 蛋白折号。
        rank: 预测秩。
    """
    if loading.shape[1] < rank:
        return None
    L = loading[:, :rank]
    (n, p) = res.shape
    pred = np.zeros((n, p))
    ok = np.isfinite(res)
    nobs = ok.sum(0)
    for k in np.unique(folds):
        target = folds == k
        anchors = (folds != k) & eligible
        if anchors.sum() < max(20, 5 * rank):
            return None
        for i in range(n):
            a = anchors & ok[i]
            if a.sum() < max(20, 5 * rank):
                return None
            X = L[a]
            G = X.T @ X
            rhs = X.T @ res[i, a]
            v = np.linalg.solve(G + 0.1 * np.eye(rank), rhs)
            pred[i, target] = L[target] @ v
    pred[:, ~eligible] = 0
    pred[:, nobs < 2] = 0
    avg = np.divide(np.sum(np.where(ok, pred, 0.0), 0), nobs, out=np.zeros(p), where=nobs > 0)
    pred -= avg
    pred[:, nobs < 2] = 0
    return pred


def _label(cfg):
    """生成潜在校正候选名。

    Args:
        cfg: 残差来源、秩和权重。
    """
    return 'fixed' if cfg[0] == 'fixed' else f'{cfg[0]}_rank{cfg[1]}_weight{cfg[2]:g}'


def repeat_latent(y, m, base, prior, transfer_audit, seed):
    """仅对重复材料估计潜在技术残差，保持每个材料的观测均值。

    Args:
        y: 蛋白丰度表。
        m: 运行元数据。
        base: QC初始偏移。
        prior: 已接受的偏移。
        transfer_audit: 迁移选择结果。
        seed: 随机种子。
    """
    Y = y.to_numpy(float)
    A = Y - base
    plates = m.plate.to_numpy()
    st = m.role.eq('study')
    audit = {'attempted': False, 'accepted': False}

    def finish(out, **kw):
        audit.update(kw)
        return (out, audit)
    if Y.shape[1] < 40:
        return finish(prior, reason='Fewer than 40 proteins; cross-protein anchor prediction withheld')
    groups = {}
    for (mat, g) in m.loc[st].groupby('material_id', sort=True):
        if 'biological_group' in g and g.biological_group.dropna().nunique() > 1:
            continue
        ids = m.index.get_indexer(g.index)
        if len(ids) >= 2 and len(set(plates[ids])) >= 2 and ((np.isfinite(Y[ids]).sum(0) >= 2).sum() >= 40):
            groups[str(mat)] = ids
    audit['n_materials'] = len(groups)
    if len(groups) < 9:
        return finish(prior, reason='Insufficient independent cross-plate repeated materials')
    estimated = int(sum((len(v) for v in groups.values())) * Y.shape[1] * 8 * len(CONFIGS))
    audit['estimated_candidate_bytes'] = estimated
    if estimated > 384 * 1024 ** 2:
        return finish(prior, reason='Repeat-latent candidate memory guard; no new repeat-only adjustment')
    audit['attempted'] = True
    res = {src: {k: _center(M, v) for (k, v) in groups.items()} for (src, M) in [('raw', Y), ('residual', A)]}
    rng = np.random.default_rng(seed + 1984)
    protein_folds = np.empty(Y.shape[1], int)
    protein_folds[rng.permutation(Y.shape[1])] = np.arange(Y.shape[1]) % 5
    keys = np.random.default_rng(seed + 732).permutation(sorted(groups))

    def folds(keys):
        return [list(v) for v in np.array_split(keys, 3) if len(v)]

    def predictions(train, te):
        loads = {src: _loadings(res[src], groups, train, 8) for src in res}
        out = {cfg: {} for cfg in CONFIGS}
        for k in te:
            ix = groups[k]
            valid = np.isfinite(Y[ix])
            nobs = valid.sum(0)
            bm = np.divide(np.sum(np.where(valid, base[ix], 0.0), 0), nobs, out=np.zeros(Y.shape[1]), where=nobs > 0)
            bcenter = base[ix] - bm
            out[CONFIGS[0]][k] = np.zeros_like(base[ix])
            for src in res:
                (L, eligible) = loads[src]
                for rank in (1, 2, 4, 8):
                    pred = _predict(res[src][k], L, eligible, protein_folds, rank)
                    for w in (0.5, 1.0):
                        if pred is None:
                            inc = np.zeros_like(base[ix])
                        else:
                            inc = w * (pred - bcenter if src == 'raw' else pred)
                            inc[:, ~eligible | (nobs < 2)] = 0
                        out[src, rank, w][k] = inc
        return out

    def rows_for(pr, te, fold):
        rows = []
        for (cfg, by_mat) in pr.items():
            for k in te:
                ix = groups[k]
                aa = A[ix]
                bb = aa - by_mat[k]
                rr = _metric(aa, bb, np.arange(len(ix)), plates[ix], k, _label(cfg), fold)
                rows.extend(rr)
        for k in te:
            ix = groups[k]
            rows.extend(_metric(A[ix], Y[ix], np.arange(len(ix)), plates[ix], k, 'raw', fold))
        return rows

    def choose(pool):
        rows = []
        for (f, te) in enumerate(folds(pool)):
            tr = [k for k in pool if k not in te]
            if len(tr) < 3:
                continue
            rows.extend(rows_for(predictions(tr, te), te, f))
        good = []
        for cfg in CONFIGS[1:]:
            a = _score(rows, _label(cfg))
            b = _score(rows, _label(cfg), 'raw')
            if _passes(a) and b is not None and (b['cross_ratio'] < 0.99):
                good.append((a['cross_ratio'], cfg))
        return (min(good, key=lambda r: r[0])[1] if good else CONFIGS[0], rows)
    oof = []
    for (f, te) in enumerate(folds(keys)):
        tr = [k for k in keys if k not in te]
        (cfg, inner) = choose(tr)
        pred = predictions(tr, te)
        for k in te:
            ix = groups[k]
            inc = pred[cfg][k]
            for (name, B) in [('fixed', A[ix]), ('raw', Y[ix]), ('selected', A[ix] - inc)]:
                oof.extend(_metric(A[ix], B, np.arange(len(ix)), plates[ix], k, name, f))
    a = _score(oof, 'selected')
    b = _score(oof, 'selected', 'raw')
    audit.update(outer_score=a, outer_vs_raw=b)
    if not _passes(a) or b is None or b['cross_ratio'] >= 0.99:
        return finish(prior, reason='Repeat-latent nested material gate failed; prior Study offsets retained')
    if transfer_audit.get('accepted'):
        prior_rows = [dict(row, model='prior_transfer') for row in transfer_audit['heldout'] if row['model'] == 'selected']
        score = _score(oof + prior_rows, 'selected', 'prior_transfer')
        audit['matched_prior_transfer_score'] = score
        if score is None:
            return finish(prior, reason='Repeat-latent and Study transfer did not evaluate identical material/fold/scope/pair support')
        audit['mean_ratio_to_accepted_transfer'] = score['cross_ratio']
        if not _passes(score):
            return finish(prior, reason='Repeat-latent did not beat accepted Study transport under matched cross/within gate')
    (cfg, inner) = choose(keys)
    if cfg[0] == 'fixed':
        return finish(prior, reason='No full-training repeat-latent candidate')
    pred = predictions(list(keys), list(keys))[cfg]
    out = prior.copy()
    meanerr = 0.0
    for k in keys:
        ix = groups[k]
        delta = pred[k]
        out[ix] = base[ix] + delta
        ok = np.isfinite(Y[ix])
        cnt = ok.sum(0)
        avg = np.divide(np.sum(np.where(ok, delta, 0.0), 0), cnt, out=np.zeros(Y.shape[1]), where=cnt > 0)
        meanerr = max(meanerr, float(np.max(np.abs(avg))))
    if meanerr > 1e-09:
        return finish(prior, reason='Observed same-material mean preservation failed')
    return finish(out, accepted=True, selected=_label(cfg), observed_material_mean_change_max_log2=meanerr, applied_repeated_runs=sum(map(len, groups.values())), reason='Repeat-specific latent correction accepted by nested held-out materials and cross-protein inference. Singleton offsets unchanged. Final refit on all training materials is descriptive.')
