"""
读取metadata、pg_matrix的函数
"""
from pathlib import Path
import numpy as np
import pandas as pd

from .files import require, read_matrix


def read_metadata(meta_file):
    """读取 metadata，校验必要列并生成进样元数据。

    输入格式已严格统一：材料列固定为 sample_name。

    Args:
        meta_file: metadata 文件路径。

    Returns:
        以 sample_id 为索引的元数据表，含 material_id、role、biological_group 等列。
    """
    path = Path(meta_file)
    m = (
        pd.read_excel(path)
        if path.suffix.lower() in (".xlsx", ".xls")
        else pd.read_csv(path)
    )
    m.columns = m.columns.str.strip().str.lower()

    # 必要列：进样标识、材料、分组和板号，缺任一列都直接报错。
    required = ["sample_id", "sample_name", "group", "plate"]
    missing = [c for c in required if c not in m.columns]
    require(not missing, f"{path} 缺少必要列：{missing}")

    require(not m[required].isna().any().any(), f"{path} 样本信息不完整")
    m["sample_id"] = m.sample_id.astype(str).str.strip()
    require(m["sample_id"].is_unique, f"{path} 存在重复的 sample_id")
    m["group"] = m.group.astype(str).str.strip()

    qc = m.group.eq("QC")
    require(qc.any() and (~qc).any(), "必须同时包含 QC 和研究样本")

    m["material_id"] = m["sample_name"].astype(str).mask(qc, "pool")
    m["role"] = np.where(qc, "calibration", "study")
    m["biological_group"] = m.group
    return m.set_index("sample_id", verify_integrity=True)


def read_protein(pg_file, meta, scale="log2"):
    """读取蛋白组矩阵，按样本列重排并转为 log2 尺度。

    Args:
        pg_file: 蛋白组文件路径。
        meta: 以 sample_id 为索引的元数据表。
        scale: log2 或 linear。

    Returns:
        protein × sample 矩阵，索引为 Protein.Group。
    """
    pg = read_matrix(pg_file)
    # read_matrix 不设索引，先显式把 Protein.Group 作为行索引，再取进样列。
    pg = pg.set_index("Protein.Group", verify_integrity=True)
    require(not pg.index.hasnans, "Protein.Group 蛋白编号为空")
    require(meta.index.isin(pg.columns).all(), f"{pg_file} 缺进样列")
    pg = pg.loc[:, meta.index]
    if scale == "linear":
        return pg
    require(scale == "log2", f"未知尺度 {scale}")
    return np.log2(pg.where(np.isfinite(pg) & pg.gt(0)))
