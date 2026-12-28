"""矩阵检查与主成分计算，不依赖绘图后端。"""
import numpy as np


def validate(data, meta):
    """核对进样与元数据，防止错位着色。

    Args:
        data: 进样 × 特征矩阵。
        meta: 同序元数据。
    """
    if data.empty or not data.index.is_unique or not data.columns.is_unique:
        raise ValueError("矩阵不能为空，进样和特征标识必须唯一")
    if not data.index.equals(meta.index):
        raise ValueError("矩阵行必须与元数据进样索引同序")


def pca(y, meta, n_components=2):
    """在归一化的 log2 丰度上分解进样协方差，缺失仅在 PCA 内按蛋白均值补齐。

    Args:
        y: 进样 × 蛋白矩阵。
        meta: 用于标注进样的元数据。
        n_components: 最多保留的主成分数。
    """
    validate(y, meta)
    if n_components < 2:
        raise ValueError("至少需要两个主成分")
    centered = y.sub(y.mean()).fillna(0).to_numpy()
    values, vectors = np.linalg.eigh(centered @ centered.T)
    values = np.maximum(values[::-1], 0)
    if values.sum() == 0:
        return None, []
    scores = meta.filter(items=["role", "plate", "biological_group"]).copy()
    n = min(n_components, len(values))
    scores[[f"PC{i+1}" for i in range(n)]] = vectors[:, ::-1][:, :n] * np.sqrt(values[:n])
    return scores, (100 * values[:n] / values.sum()).tolist()
