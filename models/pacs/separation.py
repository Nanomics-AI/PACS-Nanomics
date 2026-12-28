"""单次测量的生物组保护与板效应分解。"""
import numpy as np
import pandas as pd


def plate_component(signal, meta):
    """将与板号重合的拟合信号分离，按剩余自由度收缩转移量。

    Args:
        signal: Study × 蛋白的联合预测，仅包含可拟合蛋白。
        meta: 对应的单次测量元数据，无真实分组时使用统一 Study 角色。

    Returns:
        返回拟转入技术偏移的矩阵及板空间能量诊断。该分解不改变原尺度预测。
    """
    if not meta.index.equals(signal.index) or not meta.role.eq("study").all():
        raise ValueError("板效应分解需要同序的 Study 进样")
    if meta.material_id.duplicated().any():
        raise ValueError("重复测量不使用单次测量分解")
    group = meta.get("biological_group", meta.role)
    if group.isna().any() or meta.plate.isna().any():
        raise ValueError("板号或生物组缺失")
    # 先移除分组可解释部分。板和生物组完全混杂时不能强行归因。
    plates = pd.get_dummies(meta.plate, dtype=float)
    z = plates - plates.groupby(group).transform("mean")
    u, singular, _ = np.linalg.svd(z.to_numpy(), full_matrices=False)
    rank = int((singular > 1e-8).sum())
    if rank < plates.shape[1] - 1:
        raise ValueError("Study 内存在板与组的完全混杂，不能分解")
    basis = u[:, :rank]
    df = len(meta) - group.nunique()
    fraction = (df - rank) / df if df else 0.
    residual = (signal - signal.groupby(group).transform("mean")).to_numpy()
    projection = basis @ (basis.T @ residual)
    moved = fraction * projection
    energy = np.sum(residual**2)
    stats = dict(study=len(meta), plate_rank=rank, within_group_df=df, fraction=fraction,
                 before=np.sum(projection**2) / energy if energy else 0.,
                 after=np.sum((projection - moved)**2) / energy if energy else 0.)
    return pd.DataFrame(moved, index=signal.index, columns=signal.columns), stats
