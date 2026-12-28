"""在当前可见的研究样本内为 PACS 联合模型选择潜在维数。"""
import numpy as np
import pandas as pd

from .prediction import mask_values, repair_mask
from .joint_design import JointConvergenceError, sample_design, supported_proteins


def choose_rank(y, meta, seed, predict):
    """复用两种内部遮蔽，以原始 log2 强度的平均验证 RMSE 选秩。"""
    study = meta.role.eq("study")
    design, _ = sample_design(meta)
    limit = len(y) - design.shape[1] - 1
    values = y.loc[study].to_numpy()
    splits = []
    for j, name in enumerate(("random", "low")):
        mask = repair_mask(values, mask_values(values, seed + 90 + j, low=bool(j)), 2)
        if not mask.any():
            raise ValueError(f"PACS 自动选秩的 {name} 遮蔽没有可用的 Study 观测")
        train = y.copy()
        train.loc[study] = np.where(mask, np.nan, values)
        support = supported_proteins(train, design)
        limit = min(limit, support.sum())
        valid = mask & support[None, :]
        if not valid.any():
            raise ValueError(f"PACS 自动选秩的 {name} 遮蔽没有可预测位置")
        splits.append((name, train, valid))

    rows = []
    for rank in (1, 2, 4, 8):
        if rank >= limit:
            continue
        row = {"rank": rank, "failure": ""}
        for name, train, valid in splits:
            try:
                estimate = predict(train, rank).loc[study].to_numpy()
            except JointConvergenceError as exc:
                row["failure"] = f"{name} {exc}"
                break
            if not np.isfinite(estimate[valid]).all():
                raise ValueError(f"PACS 候选秩 {rank} 在 {name} 验证集上存在无效预测")
            row[name + "_n"] = int(valid.sum())
            row[name + "_rmse"] = np.sqrt(np.mean((values[valid] - estimate[valid])**2))
        row["mean_rmse"] = np.nan if row["failure"] else (row["random_rmse"] + row["low_rmse"]) / 2
        rows.append(row)
    if not rows:
        raise ValueError("PACS 自动选秩缺少可行的候选维数")
    scores = pd.DataFrame(rows)
    return scores


def refit_rank(scores, refit):
    """仅接受收敛的全量模型，按验证误差尝试并逐项保留不收敛原因。"""
    scores["selected"] = False
    for i in scores.dropna(subset=["mean_rmse"]).sort_values(["mean_rmse", "rank"]).index:
        try:
            result = refit(int(scores.at[i, "rank"]))
        except JointConvergenceError as exc:
            scores.at[i, "failure"] = f"全量 {exc}"
            continue
        scores.at[i, "selected"] = True
        return result
    raise JointConvergenceError("PACS 自动选秩没有可收敛的候选，" + "；".join(scores.failure))
