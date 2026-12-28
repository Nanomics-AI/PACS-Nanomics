"""消融实验的共同支持、配对效应和验收口径。"""
import numpy as np
import pandas as pd

from .scoring import errors, restore_scale, structure
from .scoring import prediction_bias


def compare_case(y, meta, mask, predictions, has_group):
    """核对各方法的观测值后，在共同支持上计算误差和 ASW。

    Args:
        y: 仅 Study 的原始 log2 矩阵。
        meta: 与 y 对齐的研究样本元数据。
        mask: 同序人工缺失编码。
        predictions: 模型名到校正尺度预测与总技术偏移的映射。
        has_group: 是否存在真实生物分组。
    """
    masked = y.mask(mask.ne(0))
    filled, raw = {}, {}
    for name, (frame, offsets) in predictions.items():
        raw[name] = restore_scale(masked, frame, offsets)
        filled[name] = frame
    quality = errors(y, mask, raw)
    bias = pd.DataFrame(prediction_bias(y, mask, raw))
    quality = quality.merge(bias.drop(columns="mae"), how="left",
                            on=["model", "mechanism", "common_n"], validate="one_to_one")
    widths = structure(filled, meta, has_group)
    return quality, widths


def contrasts(values):
    """按相同指标和相同掩码计算两个主效应及差中之差，保留原始正负号。

    Args:
        values: 含四组结果的宽表，列依次标识基准、单项以及双项。
    """
    base, features, weight, both = (values[k] for k in ("Base", "Features", "Weight", "Both"))
    return pd.DataFrame({
        "features_at_fixed": features - base, "features_at_adaptive": both - weight,
        "weight_at_base": weight - base, "weight_at_features": both - features,
        "features_main": ((features - base) + (both - weight)) / 2,
        "weight_main": ((weight - base) + (both - features)) / 2,
        "interaction": (both - weight) - (features - base),
    })


def acceptance(real, simulated, *, models=("Base", "Features", "Weight", "Both")):
    """每个数据集每项真实指标一票，每个参数每个模拟指标一票。

    Args:
        real: 含 Raw、omicsGMF 和四组校正结果的指标宽表。
        simulated: 按机制对重复取均值后的同尺度宽表，不包含 Raw。
        models: 各候选算法名称。
    """
    rows = []
    for source, data in (("observed", real), ("simulated", simulated)):
        for key, row in data.iterrows():
            metric = key[-1] if isinstance(key, tuple) else key
            weight = key[0] if isinstance(key, tuple) else np.nan
            refs = ["omicsGMF", "Raw"] if source == "observed" else ["omicsGMF"]
            if row.isna().all():
                continue
            if row.isna().any():
                raise ValueError(f"指标存在部分缺失，不能比较 {key}")
            # 正值统一表示更好。负的板号 ASW 不作为额外奖励。
            score = row if metric == "asw" else (-row.abs() if metric == "plate_asw" else -row)
            for name in models:
                rows.append(dict(source=source, mnar_weight=weight, metric=metric, model=name,
                                 value=row[name], raw=row.get("Raw", np.nan), omicsGMF=row["omicsGMF"],
                                 win=bool(score[name] > score[refs].max() + 1e-10)))
    return pd.DataFrame(rows)
