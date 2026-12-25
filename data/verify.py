import numpy as np

from .files import require


def verify(source, result, *, imputed=False):
    """检查轴顺序、有效值和阶段间允许的缺失变化。"""
    require(source.index.equals(result.index) and source.columns.equals(result.columns),
            "模型结果与输入的进样或蛋白顺序不一致")
    require(not np.isinf(result.to_numpy()).any(), "结果含无穷值")
    if imputed:
        observed = source.notna().to_numpy()
        require(np.allclose(source.to_numpy()[observed], result.to_numpy()[observed],
                            rtol=0, atol=1e-8), "插补修改了观测值")
    else:
        require(source.isna().equals(result.isna()), "归一化或校正修改了缺失位置")
