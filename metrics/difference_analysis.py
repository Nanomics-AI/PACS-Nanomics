"""按独立材料汇总并进行组间差异分析。"""
from itertools import combinations

import pandas as pd
from scipy.stats import false_discovery_control, ttest_ind_from_stats


def differential(y, meta):
    """按材料取 log2 均值，逐对做 Welch 检验，在各对比内进行 BH 校正。

    Args:
        y: 进样 × 蛋白矩阵。
        meta: 含真实生物分组的元数据，QC 不参与。
    """
    m = meta.loc[meta.role.eq("study")]
    labels = m.groupby("material_id").biological_group
    if labels.nunique().gt(1).any():
        return None, "同一材料对应多个生物组，无法执行独立组检验"
    means = y.loc[m.index].groupby(m.material_id).mean()
    groups = dict(tuple(means.groupby(labels.first())))
    results = []
    for a, b in combinations(sorted(groups), 2):
        x, z = groups[a], groups[b]
        nx, nz = x.count(), z.count()
        sx, sz = x.std(), z.std()
        valid = (nx >= 2) & (nz >= 2) & ((sx > 0) | (sz > 0))
        if not valid.any():
            continue
        mx, mz = x.mean()[valid], z.mean()[valid]
        _, p = ttest_ind_from_stats(mz, sz[valid], nz[valid], mx, sx[valid], nx[valid],
                                    equal_var=False)
        results.append(pd.DataFrame(dict(reference=a, comparison=b, n_reference=nx[valid],
                                         n_comparison=nz[valid], log2FC=mz-mx, p=p,
                                         fdr=false_discovery_control(p))))
    if not results:
        return None, "可用组别、独立材料数或方差不足"
    return pd.concat(results).rename_axis("protein").reset_index(), None


def compare_groups(frames, meta, dest):
    """按方法检验插补前的 Study 观测值，输出逐蛋白结果和各对比的火山图索引。"""
    tables = []
    for method, matrix in frames.items():
        data, reason = differential(matrix, meta)
        if data is None:
            print(f"{method} 跳过差异分析：{reason}")
            continue
        data["method"] = "Filter" if method == "Raw" else method
        tables.append(data)
    columns = ["contrast", "reference", "comparison", "method", "tested", "up", "down"]
    if not tables:
        pd.DataFrame(columns=columns).to_csv(dest / "volcano_summary.csv", index=False)
        return
    data = pd.concat(tables, ignore_index=True)
    data["contrast"] = data.groupby(["reference", "comparison"]).ngroup() + 1
    significant = data.fdr.lt(.05)
    data["up"] = significant & data.log2FC.ge(1)
    data["down"] = significant & data.log2FC.le(-1)
    summary = data.groupby(columns[:4], sort=False, as_index=False).agg(
        tested=("protein", "size"), up=("up", "sum"), down=("down", "sum"))
    data.to_csv(dest / "differential.csv", index=False)
    summary.to_csv(dest / "volcano_summary.csv", index=False)
