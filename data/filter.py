"""
按研究进样的蛋白检出数筛选样本，并提供独立的肽段过滤。

参考 omicsGMF 论文的 CPTAC 数据准备流程（GMFProteomicsPaper/Data/CPTAC_data/CPTAC_data_preparation.Rmd），
在肽段矩阵上依次完成论文规定的过滤步骤，返回逐肽段的保留标记与过滤明细，
供 prepare.py 据此重建蛋白矩阵。

论文原始步骤（均为肽段水平，作用于 peptideLog）：
1. 重叠蛋白组处理：Proteins %in% smallestUniqueGroups(...) —— 肽只保留映射到
   「最小唯一蛋白组」的（即该蛋白组不存在任何更小的、单独出现的蛋白子组）。
2. 去反库（decoys）：Reverse != "+"。
3. 去污染物（contaminants）：Potential.contaminant != "+"。
4. 缺失率过滤：filterNA(pNA=0.9) —— 保留至少在 10% 样本中被观测到的肽。

本项目数据（Spectronaut 导出的 pr_matrix.tsv）没有 Reverse / Potential.contaminant 列，
故第 2、3 步在此跳过，仅实现第 1、4 步，并在审计记录中说明。
"""

from .files import require, read_matrix


def screen_proteins(pg, meta, min_study, fraction, has_group):
    """按总观测数及任一真实生物组的检出比例筛选蛋白，未知分组时用全部 Study。

    Args:
        pg: 蛋白 × 进样的 log2 矩阵，列已按元数据对齐。
        meta: 进样角色和真实生物组。
        min_study: 所有 Study 合计的最低有效进样数。
        fraction: 最低检出比例，零只执行原有计数限制。
        has_group: 是否声明真实分组，避免把单次样本编号当作独立组。
    """
    require(type(fraction) in (float, int) and 0 <= fraction <= 1,
            "min_study_fraction 应在 0 到 1 之间")
    study = meta.loc[meta.role.eq("study")]
    valid = pg.loc[:, study.index].notna()
    counts = valid.sum(axis=1).to_frame("study_count")
    if has_group and fraction:
        require(study.biological_group.notna().all(), "Study 生物分组缺失")
        rate = valid.T.groupby(study.biological_group).mean().max(axis=0)
    else:
        rate = valid.mean(axis=1)
    counts["detection_fraction"] = rate
    counts["kept"] = counts.study_count.ge(min_study) & rate.ge(fraction)
    return counts


def screen_samples(pg, meta, min_proteins):
    """按每次进样检出的蛋白组数筛选研究样本，保留全部校准进样。

    Args:
        pg: read_protein 返回的对数矩阵，原始非正值和非有限值已置空。
        meta: 以进样编号为索引的元数据。
        min_proteins: 研究进样至少需要检出的蛋白组数，0 表示仅统计。
    """
    require(type(min_proteins) is int and min_proteins >= 0, "min_proteins 需为非负整数")
    screen = meta[["plate", "group", "role"]].copy()
    screen["detected_proteins"] = pg.loc[:, meta.index].count()
    study = screen.role.eq("study")
    screen["kept"] = ~study | screen.detected_proteins.ge(min_proteins)
    require((study & screen.kept).any(), "min_proteins 筛选后没有研究样本")
    return screen


def smallest_unique_groups(protein_groups):
    """找出「最小唯一蛋白组」的集合。

    蛋白组用分号分隔多个蛋白，例如 "A;B;C"。若存在另一个蛋白组 "A;B" 是它的
    真子集，则 "A;B;C" 不是最小唯一组（其共享肽是冗余的），应予剔除。
    返回所有不存在更小真子集的蛋白组（保持原字符串形式）。

    Args:
        protein_groups: 可迭代的蛋白组字符串（如 "A;B"、"A;B;C"）。

    Returns:
        最小唯一组的集合（set[str]）。
    """
    # 归一化每个蛋白组为有序蛋白集合，去重后用于子集判断。
    parsed = {g: frozenset(p.strip() for p in g.split(";") if p.strip()) for g in set(protein_groups)}
    keep = set()
    for g, s in parsed.items():
        # 若存在另一个组，其蛋白集合是 s 的真子集，则 g 不是最小唯一组。
        has_smaller = any(s2 < s for g2, s2 in parsed.items() if g2 != g)
        if not has_smaller:
            keep.add(g)
    return keep


def filter_peptides(pr, min_observed_fraction=0.1):
    """对肽段矩阵执行论文规定的过滤，返回保留标记与明细。

    步骤（按论文顺序）：
    1. 重叠蛋白组处理：只保留 Protein.Group 属于最小唯一组的肽。
    2. 缺失率过滤：保留在至少 min_observed_fraction 比例样本中被观测到的肽。
       （去反库、去污染物因数据缺少 Reverse / Potential.contaminant 列而跳过。）

    Args:
        pr: 肽段矩阵 DataFrame，需含 Protein.Group 列，其余列为样本强度。
        min_observed_fraction: 缺失率过滤阈值，默认 0.1（对应论文 pNA=0.9）。

    Returns:
        过滤后的肽段矩阵 DataFrame，并保留原列顺序。
    """
    require("Protein.Group" in pr.columns, "肽段矩阵缺少 Protein.Group 列")
    # 样本列为除 Protein.Group 外的其余列。
    sample_cols = [c for c in pr.columns if c != "Protein.Group"]
    require(len(sample_cols) > 0, "肽段矩阵没有样本列")

    # 步骤 1：重叠蛋白组处理。
    groups = pr["Protein.Group"].astype(str)
    keep_groups = smallest_unique_groups(groups.unique())
    by_group = groups.isin(keep_groups)

    # 步骤 2：缺失率过滤（保留在足够比例样本中有观测的肽）。
    # 与论文 zeroIsNA 对齐：0 值同样视为未观测（Spectronaut 中 0 表示未检测到）。
    intensity = pr[sample_cols]
    observed = intensity.notna() & intensity.ne(0)
    enough_obs = observed.sum(axis=1) >= (min_observed_fraction * len(sample_cols))

    keep = by_group & enough_obs
    return pr.loc[keep].copy()


def filter_proteins_by_peptide(pg, pr_file, audit, min_observed_fraction=0.1):
    """按肽段过滤结果筛掉蛋白矩阵中不再有保留肽的蛋白。

    蛋白矩阵 pg_matrix 是搜库软件独立导出的（蛋白丰度已算好，不从肽段聚合），
    因此过滤肽段后只能「整体保留或丢弃蛋白」，无法重新聚合蛋白丰度。
    这里丢弃「没有任何保留肽」的蛋白，蛋白丰度保持原值不变。

    Args:
        pg: protein × sample 蛋白矩阵，索引为 Protein.Group。
        pr_file: 肽段矩阵文件路径（pr_matrix.tsv 等）。
        audit: 用于记录过滤统计的字典。
        min_observed_fraction: 缺失率过滤阈值，默认 0.1（对应论文 pNA=0.9）。

    Returns:
        过滤后的蛋白矩阵（protein × sample）。
    """
    pr = read_matrix(pr_file)
    # 仅保留参与分析的进样，避免注释列和已剔除进样计入观测比例。
    pr = pr.loc[:, ["Protein.Group", *pg.columns]]
    filtered = filter_peptides(pr, min_observed_fraction=min_observed_fraction)
    # 保留肽对应的蛋白组集合。
    kept_groups = set(filtered["Protein.Group"])
    # 记录被丢弃的蛋白组（在 pg 中但已无保留肽）。
    dropped = pg.index.difference(kept_groups).tolist()
    audit["filter"] = dict(
        input_peptides=len(pr),
        retained_peptides=len(filtered),
        dropped_peptides=len(pr) - len(filtered),
        min_observed_fraction=min_observed_fraction,
        input_proteins=len(pg),
        retained_proteins=len(pg.index.intersection(kept_groups)),
        dropped_proteins=len(dropped),
        note="去反库/去污染物因数据缺少 Reverse/Potential.contaminant 列而跳过",
    )
    return pg.loc[pg.index.intersection(kept_groups)]
