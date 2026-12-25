"""从一次阶段输出生成可独立复核的统计表。"""
from .analysis import differential, pca
from .quality import repeat_cv, summarize
from .imputation.coverage import coverage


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
        repeat_cv(y.where(initial.notna()), meta).to_csv(folder / "repeat_cv.csv", index=False)
    else:
        details["repeat_skip"] = "未声明跨板重复"
    scores, details["variance_pct"] = pca(y, meta)
    if scores is not None:
        scores.to_csv(folder / "pca.csv")
    if cfg.get("has_biogrp", True):
        diff, reason = differential(y, meta)
        if diff is not None:
            diff.to_csv(folder / "differential.csv", index=False)
        else:
            details["diff_skip"] = reason
    else:
        details["diff_skip"] = "生物分组未知，跳过组间差异检验"
    return stats, details
