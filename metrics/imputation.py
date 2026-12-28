"""在相同人工遮蔽位置比较各方法恢复到原始尺度的预测。"""
import numpy as np
import pandas as pd

from .scoring import restore_scale


def compare_predictions(row, y, mask, records):
    """按缺失机制返回本轮误差和共同预测点，保留各组遮蔽总数。"""
    rows = []
    masked = y.mask(mask.ne(0))
    codes = mask.to_numpy()
    if not np.array_equal(np.bincount(codes.ravel(), minlength=3)[1:], [row.mcar_count, row.mnar_count]):
        raise ValueError(f"{row.case} 掩码计数不符")
    points = pd.DataFrame({"truth": y.to_numpy()[codes > 0], "code": codes[codes > 0]})
    for method, record in records.items():
        points[method] = restore_scale(masked, *record[:2]).to_numpy()[codes > 0]
    common = points[np.isfinite(points).all(axis=1)]
    if len(common) < 2:
        raise ValueError(f"{row.case} 缺少共同预测值")
    for mechanism, code in [("ALL", None), ("MCAR", 1), ("MNAR", 2)]:
        masked_points = points if code is None else points[points.code == code]
        if masked_points.empty:
            continue
        part = common if code is None else common[common.code == code]
        for method in records:
            predicted = int(np.isfinite(masked_points[method]).sum())
            delta = part[method] - part.truth
            rows.append(dict(case=row.case, mnar_weight=row.mnar_weight, repeat=row.repeat,
                             method=method, mechanism=mechanism, common_n=len(part),
                             masked=len(masked_points), predicted=predicted,
                             coverage=predicted / len(masked_points),
                             common_coverage=len(part) / len(masked_points),
                             mae=delta.abs().mean(), rmse=np.sqrt((delta ** 2).mean()),
                             pearson=part.truth.corr(part[method]) if len(part) > 1 else np.nan))
    return rows, common
