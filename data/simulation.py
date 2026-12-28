"""读取模拟输入并校验遮蔽矩阵的指纹。"""
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def inputs(root):
    """每个工作进程只读一次同一批预处理表。

    Args:
        root: 含已生成掩码和标准输入的模拟目录。
    """
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    def read(key):
        """保留原始标识符并按双精度往返读取数值。"""
        frame = pd.read_csv(root / "data" / (key + ".csv"), index_col=0,
                            float_precision="round_trip", dtype=str if key == "metadata" else None)
        frame.index = frame.index.astype(str)
        return frame
    y, meta, h, features = map(read, ("protein", "metadata", "help", "features"))
    if not cfg["data"]["has_biogrp"]:
        meta["biological_group"] = meta.role
    if not cfg["data"]["repeat"] and not meta.loc[meta.role.eq("study"), "material_id"].is_unique:
        raise ValueError("单次测量的研究材料出现重复")
    return y, meta, h, features, cfg


def fingerprint(matrix):
    """计算进样 × 蛋白值和缺失位置的指纹，统一缺失浮点表示。"""
    values = matrix.to_numpy(dtype="<f8", copy=True)
    values[np.isnan(values)] = np.nan
    return sha256(values.tobytes()).hexdigest()
