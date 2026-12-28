"""单次测量联合校正后的检出率残差调整。"""
import numpy as np
import pandas as pd


def coverage_offset(observed, meta):
    """从可见蛋白估计检出率关联的偏移，保持各组每个蛋白的观测均值。

    Args:
        observed: 仅 Study 的进样 × 蛋白联合校正表，天然及人工缺失均为空。
        meta: 与表同序的 Study 信息，无真实组时 biological_group 为统一角色。
    """
    if not observed.index.equals(meta.index) or not meta.role.eq("study").all():
        raise ValueError("检出率校正仅接受同序 Study 进样")
    if meta.material_id.duplicated().any():
        raise ValueError("重复测量应保留材料内对比，不能启用单次测量校正")
    groups = meta.get("biological_group", meta.role)
    if groups.isna().any():
        raise ValueError("检出率校正需要完整分组")
    ok = observed.notna()
    rate = ok.mean(axis=1)
    z = rate - rate.groupby(groups).transform("mean")
    residual = observed - observed.groupby(groups).transform("mean")
    # 每个蛋白只在有观测的进样上中心化。用全组的平方和做分母，
    # 使支持少的蛋白自然收缩。缺失位也使用同一估计，不能从插补值反推检出率。
    denominator = float(z @ z)
    if denominator <= 1e-12:
        return pd.DataFrame(0., index=observed.index, columns=observed.columns)
    coef = (z.to_numpy() @ residual.fillna(0).to_numpy()) / denominator
    center = ok.mul(z, axis=0).groupby(groups).transform("sum")
    count = ok.groupby(groups).transform("sum")
    design = (center / count.clip(lower=1)).rsub(z, axis=0).where(count.gt(0), 0.)
    return design * coef
