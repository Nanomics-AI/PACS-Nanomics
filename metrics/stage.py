"""从一次阶段输出生成可独立复核的统计表。"""
from .difference_analysis import differential
from .pca import pca
from .results_log import save_table
from .scoring import coverage, repeat_cv, summarize


def evaluate(y, meta, cfg, initial, folder, before=None):
    """计算单阶段指标并保存分析明细。

    Args:
        y: 当前矩阵，meta 为同序元数据。
        cfg: 数据集声明，控制生物分组与跨板重复分析。
        initial: 预处理后的矩阵，提供原始观测位置。
        folder: 本阶段分析目录。
        before: 仅插补阶段传入前一步矩阵。
    """
    folder.mkdir(parents=True)
    repeat = cfg.get("repeat", True)
    stats = summarize(y, meta, repeat=repeat, observed=initial.notna())
    if before is not None:
        stats.update(coverage(before, y, meta))
    details = {}
    if repeat:
        save_table(repeat_cv(y.where(initial.notna()), meta), folder / "repeat_cv.csv")
    else:
        details["repeat_skip"] = "未声明跨板重复"
    scores, details["variance_pct"] = pca(y, meta)
    if scores is not None:
        save_table(scores, folder / "pca.csv", index=True)
    if cfg.get("has_biogrp", True):
        diff, reason = differential(y, meta)
        if diff is not None:
            save_table(diff, folder / "differential.csv")
        else:
            details["diff_skip"] = reason
    else:
        details["diff_skip"] = "生物分组未知，跳过组间差异检验"
    return stats, details
