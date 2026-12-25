"""提取特征协变量。

1. 肽段级别的特征协变量：从肽段报告提取理化特征，按蛋白组聚合。
2. 样本级别的特征协变量：从 metadata 生成样本设计矩阵。
"""

import numpy as np
import pandas as pd

from .files import read_matrix, require


def make_feature_from_peptide(pg, pr_file, audit):
    """从肽段报告矩阵提取前体特征，按蛋白组聚合为特征矩阵。

    Args:
        pg: protein × sample 矩阵，行索引为蛋白组，列索引为样本。
        pr_file: 肽段报告文件路径（pr_matrix.tsv 等）。
        audit: 用于记录前体筛选统计的字典。

    Returns:
        protein × feature 矩阵，行索引为蛋白组，列索引为特征。
        每个蛋白组对应肽段取组内中位数：peptide_length、
        peptide_GRAVY、precursor_charge、unmodified_mz。
    """
    # read_matrix 不设索引，Protein.Group 作为普通列读取。
    r = read_matrix(pr_file)
    cols = ["Protein.Group", "Precursor.Id", "Stripped.Sequence", "Precursor.Charge"]
    require(set(cols).issubset(r.columns), f"{pr_file} 缺少前体字段列")
    r = r.loc[r["Protein.Group"].isin(pg.index)]
    require(
        set(r["Protein.Group"]) == set(pg.index) and r["Precursor.Id"].is_unique,
        "Precursor mapping mismatch",
    )
    light = ~r["Precursor.Id"].str.contains("SILAC-[KR]-H")
    keep = light & r[pg.columns].gt(0).any(axis=1)
    audit["precursors"] = dict(
        matched=len(r), heavy=int((~light).sum()), retained=int(keep.sum())
    )
    r = r.loc[keep, cols].copy()
    ids = pg.index[pg.index.isin(r["Protein.Group"])]
    audit["excluded_protein_groups"] = pg.index.difference(ids).tolist()

    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    from pyteomics import mass

    seq, charge = r["Stripped.Sequence"], r["Precursor.Charge"]
    require(
        charge.gt(0).all() and seq.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+").all(),
        "Invalid sequence or charge",
    )
    r["peptide_length"] = seq.str.len()
    r["peptide_GRAVY"] = seq.map({s: ProteinAnalysis(s).gravy() for s in seq.unique()})
    r["precursor_charge"] = charge
    r["unmodified_mz"] = [mass.fast_mass(s, charge=int(z)) for s, z in zip(seq, charge)]
    fields = ["peptide_length", "peptide_GRAVY", "precursor_charge", "unmodified_mz"]
    return r.groupby("Protein.Group")[fields].median().loc[ids]


def make_feature_from_sample(meta, biogrp=True):
    """提取样本级别的特征设计矩阵。

    Args:
        meta: 以 sample_id 为索引的元数据表，需含 plate 和 biological_group 列。
        biogrp: 是否加入生物分组的 one-hot 列，默认 True。

    Returns:
        study sample × feature 设计矩阵，含截距、plate 的 one-hot，
        以及可选 biological_group 的 one-hot（去掉首个分组避免共线）。
    """
    # 过滤掉 QC，只保留非 QC 样本
    if "group" in meta.columns:
        is_qc = meta["group"].astype(str).str.strip().eq("QC")
    elif "role" in meta.columns:
        is_qc = meta["role"].astype(str).str.strip().eq("calibration")
    elif "biological_group" in meta.columns:
        is_qc = meta["biological_group"].astype(str).str.strip().eq("QC")
    else:
        raise KeyError("元数据缺少用于识别 QC 的列（group / role / biological_group）")

    study_meta = meta.loc[~is_qc].copy()
    require(len(study_meta) > 0, "过滤 QC 后没有剩余的研究样本")
    # plate 作为类别变量做 one-hot，去掉首个类别保留满秩。
    design = pd.get_dummies(
        study_meta["plate"].astype(str), prefix="plate", drop_first=True
    )
    design = design.astype(float)

    if biogrp:
        groups = study_meta["biological_group"].astype(str)
        # QC 已占一组，研究样本的生物分组至少还需要一组才有区分度。
        require(groups.nunique() > 1, "生物分组至少需要两组")
        grp = pd.get_dummies(groups, prefix="biogrp", drop_first=True).astype(float)
        design = pd.concat([design, grp], axis=1)

    design.insert(0, "intercept", 1.0)
    return design


# 测试一下
if __name__ == "__main__":
    import sys
    from pathlib import Path

    from .read_file import read_metadata, read_protein

    root = Path(__file__).parent.parent / "input" / "dyf"
    meta_file = root / "metadata.xlsx"
    pg_file = root / "pg_matrix.tsv"
    pr_file = root / "pr_matrix.tsv"

    meta = read_metadata(meta_file)
    pg = read_protein(pg_file, meta)

    peptides_features = make_feature_from_peptide(pg, pr_file, audit=dict())
    print("肽段特征矩阵形状:", peptides_features.shape, file=sys.stderr)

    sample_features = make_feature_from_sample(meta)
    print("非QC样本设计矩阵形状:", sample_features.shape, file=sys.stderr)
    print(sample_features.head())
    # python -m data.features
