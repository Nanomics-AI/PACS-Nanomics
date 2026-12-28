"""GMF选秩与重复材料插补策略。"""
import numpy as np


def repair_mask(y, proposed, min_train=1):
    """修复会破坏训练支持的遮蔽。

    Args:
        y: Study丰度矩阵。
        proposed: 候选遮蔽掩码。
        min_train: 行列最少保留观测数。
    """
    obs = np.isfinite(y)
    mask = np.asarray(proposed, bool).copy() & obs
    for i in np.flatnonzero(mask.any(1)):
        need = min(min_train, int(obs[i].sum())) - int((obs[i] & ~mask[i]).sum())
        if need > 0:
            mask[i, np.flatnonzero(mask[i])[:need]] = False
    for j in np.flatnonzero(mask.any(0)):
        need = min(min_train, int(obs[:, j].sum())) - int((obs[:, j] & ~mask[:, j]).sum())
        if need > 0:
            mask[np.flatnonzero(mask[:, j])[:need], j] = False
    if mask.any():
        mask &= connected_support(obs & ~mask)
    train = obs & ~mask
    assert not (mask & ~(train.any(0)[None, :] & train.any(1)[:, None])).any()
    return mask


def connected_support(observed):
    """判断样本和蛋白是否通过观测值连通。

    Args:
        observed: 观测位置掩码。
    """
    from scipy.sparse import csr_matrix, bmat
    from scipy.sparse.csgraph import connected_components
    obs = np.asarray(observed, bool)
    (n, p) = obs.shape
    a = csr_matrix(obs)
    graph = bmat([[None, a], [a.T, None]], format='csr')
    (_, label) = connected_components(graph, directed=False)
    return (label[:n, None] == label[None, n:]) & obs.any(1)[:, None] & obs.any(0)[None, :]


def block_mask(y, groups, seed, rate=0.12):
    """按材料和蛋白整块遮蔽，避免重复测量泄漏。

    Args:
        y: Study丰度矩阵。
        groups: 材料行号分组。
        seed: 随机种子。
        rate: 遮蔽比例。
    """
    obs = np.isfinite(y)
    rng = np.random.default_rng(seed)
    ma = np.zeros_like(obs)
    nr = obs.sum(1)
    nc = obs.sum(0)
    for g in rng.permutation(len(groups)):
        ix = np.asarray(groups[g])
        eligible = np.flatnonzero(obs[ix].any(0))
        eligible = rng.permutation(eligible)
        for j in eligible:
            if rng.random() >= rate:
                continue
            ii = ix[obs[ix, j]]
            if nc[j] - len(ii) < min(2, obs[:, j].sum()) or np.any(nr[ii] - 1 < np.minimum(2, obs[ii].sum(1))):
                continue
            ma[ii, j] = True
            nr[ii] -= 1
            nc[j] -= len(ii)
    support = connected_support(obs & ~ma)
    for ix in groups:
        ix = np.asarray(ix)
        bad = (ma[ix] & ~support[ix]).any(0)
        ma[np.ix_(ix, np.flatnonzero(bad))] = False
    return ma


def mask_values(y, seed, low=False):
    """在已有观测中抽取内部遮蔽位置。

    Args:
        y: Study丰度矩阵。
        seed: 随机种子。
        low: 是否偏向低丰度观测。
    """
    rng = np.random.default_rng(seed)
    obs = np.isfinite(y)
    pr = np.where(y < np.nanquantile(y, 0.35), 0.23, 0.04) if low else 0.12
    mask = obs & (rng.random(y.shape) < pr)
    return repair_mask(y, mask)


def choose_policy(rows, tolerance=1.02, required_masks=('random', 'low')):
    """按内部遮蔽误差选择插补模型。

    Args:
        rows: 各遮蔽策略误差。
        tolerance: 容许误差比。
        required_masks: 必需的遮蔽策略。
    """
    ratios = {}
    for mask in required_masks:
        a = [r for r in rows if r.get('mask') == mask]
        if len(a) != 1:
            continue
        r = a[0]
        f = r.get('fixed_rmse')
        j = r.get('joint_rmse')
        if f is None or j is None or (not np.isfinite(f)) or (not np.isfinite(j)):
            continue
        ratios[mask] = float(j / f) if f > 1e-12 else 1.0 if j <= 1e-12 else None
    use = len(ratios) == len(required_masks) and all((v is not None and v <= tolerance for v in ratios.values())) and (np.mean(list(ratios.values())) < 1.0)
    return {'selected': 'joint_refit' if use else 'fixed_transport', 'inner_joint_to_fixed_ratio': ratios, 'reason': 'All required inner masks noninferior and mean RMSE improved' if use else 'Inner prediction evidence insufficient for joint refit; retain fixed raw predictor', 'threshold': tolerance, 'selection_scope': 'Inner study holdouts only; not independent native missing truth'}


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def repeat_proxy(observed, offset, meta):
    """仅利用同材料的其他测量预测当前样本。

    Args:
        observed: 已观测丰度。
        offset: 技术偏移。
        meta: Study元数据。
    """
    y = np.asarray(observed, float)
    o = np.asarray(offset, float)
    z = y - o
    proxy = np.full_like(z, np.nan)
    for (_, g) in meta.groupby(['role', 'material_id'] if 'role' in meta else 'material_id', sort=True):
        if len(g) < 2:
            continue
        ix = meta.index.get_indexer(g.index)
        v = z[ix]
        ok = np.isfinite(v)
        count = ok.sum(0)
        s = np.nansum(v, 0)
        den = count[None, :] - ok
        est = np.divide(s[None, :] - np.where(ok, v, 0.0), den, out=np.full_like(v, np.nan), where=den > 0)
        proxy[ix] = est + o[ix]
    return proxy


def blend(pred, proxy, w):
    """在有同材料预测的位置混合两种估计。

    Args:
        pred: GMF预测。
        proxy: 同材料预测。
        w: 同材料权重。
    """
    if not w:
        return np.asarray(pred, float).copy()
    return np.where(np.isfinite(proxy) & np.isfinite(pred), (1 - w) * pred + w * proxy, pred)


def scores(truth, mask, pred, proxy):
    """比较不同混合权重的遮蔽误差。

    Args:
        truth: 原始观测。
        mask: 遮蔽掩码。
        pred: GMF预测。
        proxy: 同材料预测。
    """
    out = {}
    for w in WEIGHTS:
        q = blend(pred, proxy, w)
        ok = mask & np.isfinite(truth)
        out[str(w)] = float(np.sqrt(np.mean((q[ok] - truth[ok]) ** 2))) if ok.any() and np.isfinite(q[ok]).all() else None
    return out


def choose_blend(rows, policy, required_masks=('random', 'low')):
    """选择同材料辅助插补的权重。

    Args:
        rows: 遮蔽误差记录。
        policy: 已选的预测模型。
        required_masks: 必需遮蔽类型。
    """
    base = policy['selected']
    ratios = {}
    chosen = 0.0
    for w in WEIGHTS[1:]:
        v = []
        for lab in required_masks:
            r = [r for r in rows if r.get('mask') == lab]
            s = r[0].get(base + '_repeat_scores', {}) if len(r) == 1 else {}
            (a, b) = (s.get('0.0'), s.get(str(w)))
            if a is None or b is None or a <= 1e-12:
                break
            v.append(b / a)
        if len(v) == len(required_masks):
            ratios[str(w)] = v
    valid = [(np.mean(v), float(k)) for (k, v) in ratios.items() if max(v) <= 1.02 and np.mean(v) < 0.99]
    if valid:
        chosen = min(valid)[1]
    return dict(repeat_weight=chosen, repeat_inner_ratios=ratios, repeat_policy='Same-material leave-target-out proxy, selected on required inner masks; no effect on observed normalization or singleton prediction')


def outer_blend_gate(results, required_masks=('random', 'low')):
    """用外层留出判断是否允许重复材料辅助。

    Args:
        results: 外层遮蔽结果。
        required_masks: 必需遮蔽类型。
    """
    ratios = {}
    for lab in required_masks:
        a = [r for r in results if r.get('mask') == lab and r.get('model') == 'Selected predictor']
        b = [r for r in results if r.get('mask') == lab and r.get('model') == 'HELP-guided repeat predictor']
        if len(a) != 1 or len(b) != 1:
            continue
        (x, y) = (a[0].get('rmse'), b[0].get('rmse'))
        if x is None or y is None or (not np.isfinite(x)) or (not np.isfinite(y)) or (x <= 1e-12):
            continue
        ratios[lab] = float(y / x)
    passed = len(ratios) == len(required_masks) and max(ratios.values()) <= 1.02 and (np.mean(list(ratios.values())) < 0.99)
    return dict(passed=bool(passed), outer_ratios=ratios, scope='Outer artificial-mask candidate policy screen; use as release guard, not independent evidence for final full-data weight')


def rmse(data, predicted, mask):
    """计算内部遮蔽位置的均方根误差。

    Args:
        data: 原始观测。
        predicted: 预测值。
        mask: 遮蔽掩码。
    """
    return float(np.sqrt(np.mean((predicted[mask] - data[mask]) ** 2)))


def impute_study(values, meta, seed, initial, accepted, frozen, model, fixed, joint, choose):
    """选择插补模型，只有同材料重复才允许使用其他测量的预测。

    Args:
        values: Study 原始 log2 丰度。
        meta: Study 运行元数据。
        seed: 内外层遮蔽种子。
        initial: QC 初始偏移。
        accepted: 联合选择后的技术偏移。
        frozen: 固定偏移模型。
        model: 最终联合模型。
        fixed: 按指定秩拟合固定偏移模型的函数。
        joint: 联合更新函数。
        choose: 选择秩并重新拟合的函数。
    """
    import warnings

    labels = ("random", "low", "sample-block")
    groups = list(meta.groupby("material_id", sort=False).indices.values())

    def holdout(data, label, split):
        if label == "sample-block":
            return block_mask(data, groups, split)
        return repair_mask(data, mask_values(data, split, label == "low"), 2)

    def policy_for(data, rank, split):
        rows = []
        for j, label in enumerate(labels):
            mask = holdout(data, label, split + j)
            if not mask.any():
                continue
            train = data.copy()
            train[mask] = np.nan
            try:
                before = fixed(train, rank)
                after, offsets = joint(train, before)
            except RuntimeError as exc:
                warnings.warn(str(exc), RuntimeWarning)
                continue
            adjusted = offsets
            proxy = repeat_proxy(train, adjusted, meta)
            a, b = before.mean() + initial, after.mean() + adjusted
            rows.append(dict(mask=label, fixed_rmse=rmse(data, a, mask), joint_rmse=rmse(data, b, mask),
                             fixed_transport_repeat_scores=scores(data, mask, a, proxy),
                             joint_refit_repeat_scores=scores(data, mask, b, proxy)))
        policy = choose_policy(rows, required_masks=labels)
        policy.update(choose_blend(rows, policy, required_masks=labels))
        return policy

    def predict(data, before, after, adjusted, policy):
        raw = after.mean() + adjusted if policy["selected"] == "joint_refit" else before.mean() + initial
        proxy = repeat_proxy(data, adjusted, meta)
        return raw, blend(raw, proxy, policy["repeat_weight"])

    policy = policy_for(values, frozen.rank, seed + 90)
    if policy["repeat_weight"]:
        results = []
        for j, label in enumerate(labels):
            mask = holdout(values, label, seed + 10 + j)
            if not mask.any():
                break
            train = values.copy()
            train[mask] = np.nan
            try:
                before = choose(train, seed + 30 + j)
                after, offsets = joint(train, before)
                inner = policy_for(train, before.rank, seed + 70 + j * 10)
            except RuntimeError as exc:
                warnings.warn(str(exc), RuntimeWarning)
                break
            raw, assisted = predict(train, before, after, offsets, inner)
            results.append(dict(mask=label, model="Selected predictor", rmse=rmse(values, raw, mask)))
            results.append(dict(mask=label, model="HELP-guided repeat predictor", rmse=rmse(values, assisted, mask)))
        if not outer_blend_gate(results, labels)["passed"]:
            policy["repeat_weight"] = 0.0
    _, predicted = predict(values, frozen, model, accepted, policy)
    observed = np.isfinite(values)
    support = connected_support(observed) & (observed.sum(0) >= 3) & (observed.sum(1)[:, None] >= 3)
    return np.where(observed, values - accepted, np.where(support, predicted - accepted, np.nan))

