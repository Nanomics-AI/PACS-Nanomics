"""
统计插补后的覆盖率
"""

import numpy as np


def coverage(before, after, meta):
    """统计原始研究样本缺失位的填补数量和分布。

    Args:
        before: 插补前的 log2 矩阵。
        after: 同尺度插补结果。
        meta: 同序元数据。
    Returns:
        返回覆盖率字典
    """
    study = meta.role.eq("study")
    missing = before.loc[study].isna()
    values = after.loc[study].to_numpy()[missing.to_numpy()]
    filled = values[np.isfinite(values)]
    return dict(
        filled=len(filled),
        fill_pct=100 * len(filled) / len(values) if len(values) else None,
        filled_median_log2=float(np.median(filled)) if len(filled) else None,
    )
