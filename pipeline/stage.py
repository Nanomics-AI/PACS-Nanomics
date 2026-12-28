"""分开调度阶段计算和可选的质量图。"""
import pandas as pd

from metrics.stage import evaluate as measure
from visualization.stage import render_stage


def evaluate(y, meta, cfg, initial, folder, before=None, *, plots=()):
    """仅在需要出图时读取已发布的主成分表。"""
    stats, details = measure(y, meta, cfg, initial, folder, before)
    if plots:
        scores = None
        if "pca" in plots and details["variance_pct"]:
            scores = pd.read_csv(folder / "pca.csv", index_col=0)
            scores.index = y.index
        render_stage(y, meta, initial, folder, plots, scores, details)
    return stats, details
