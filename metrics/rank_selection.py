"""读取并核对已拟合模型的选秩记录。"""
import numpy as np
import pandas as pd


def pacs_scores(scores):
    """验证 PACS 实际入选的秩在收敛候选中误差最小。"""
    if "failure" not in scores:
        scores["failure"] = ""
    scores["failure"] = scores.failure.fillna("")
    valid = scores[scores.failure.eq("")]
    if (scores.selected.sum() != 1 or valid.selected.sum() != 1
            or valid.loc[valid.selected, "mean_rmse"].item() != valid.mean_rmse.min()):
        raise ValueError("PACS3 选秩记录与收敛情况或验证误差不一致")
    return scores[["rank", "mean_rmse", "selected", "failure"]].rename(columns={"mean_rmse": "score"})


def rank_scores(folder, method):
    """归并原生选秩记录，保留各方法自己的验证准则。"""
    if method == "PACS3":
        scores = pacs_scores(pd.read_csv(folder / "pacs/fit/primary/rank_selection.csv"))
        scores["criterion"] = "Study RMSE"
    elif method == "omicsGMF":
        folds = pd.read_csv(folder / "omicsGMF/rank_selection.csv")
        scores = folds.groupby("ncomp", as_index=False).agg(score=("mse", "mean"), selected=("selected", "all"))
        scores = scores.rename(columns={"ncomp": "rank"})
        scores["criterion"] = "GMF CV MSE"
        scores["failure"] = ""
        if scores.selected.sum() != 1 or scores.loc[scores.selected, "score"].item() != scores.score.min():
            raise ValueError(f"{method} 选秩记录与验证误差不一致")
    else:
        raise ValueError(f"未定义 {method} 的选秩记录格式")
    return scores.assign(method=method)[["method", "rank", "criterion", "score", "selected", "failure"]]


def simulation_ranks(root, row):
    """汇总同一掩码下两种方法实际选中的秩。"""
    with np.load(root / "factorial" / row.case / "PACS3.npz") as archive:
        scores = pacs_scores(pd.DataFrame.from_records(archive["rank_selection"]))
    pacs_rank = scores.loc[scores.selected, "rank"].item()
    gmf = rank_scores(root / row.case / "omicsGMF", "omicsGMF")
    return dict(case=row.case, mnar_weight=row.mnar_weight, repeat=row.repeat,
                PACS3=pacs_rank, omicsGMF=gmf.loc[gmf.selected, "rank"].item(),
                failure="；".join(scores.loc[scores.failure.ne(""), "failure"]))
