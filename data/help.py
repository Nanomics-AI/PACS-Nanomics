"""
HELPs矩阵的处理
"""

import sys
import numpy as np
import pandas as pd

from .files import require, read_matrix
from .help_methods import DEFAULT_FILTER, DEFAULT_COMPLETENESS, DEFAULT_SELECTION


def processing_helps(
    helps_file,
    helps_sheet,
    meta,
    filter_method=DEFAULT_FILTER,
    completeness_method=DEFAULT_COMPLETENESS,
    select_method=DEFAULT_SELECTION,
):
    """读取 HELPs 报告并筛选 HELP。

    Args:
        helps_file: HELPs 数据路径。
        helps_sheet: HELPs 的 sheet 名（可为 None，取第一个表）。
        meta: 以 sample_id 为索引的元数据表，role 为 calibration 的行用于计算 QC CV。
        filter_method: HELPS_FILTER_METHODS 中的筛选配置对象，默认使用 p8_7。
        completeness_method: HELPS_COMPLETENESS_METHODS 中的完整性配置对象，默认使用 complete。
        select_method: 完整性筛选后的 QC 优选配置，默认 all。CV 策略要求至少两次有效 QC。

    Returns:
        行为肽段、列为进样的线性 AUC 矩阵，attrs 中保存筛选明细和阈值尝试记录。
    """
    helps_data = read_matrix(helps_file, sheet_name=helps_sheet)
    return filter_helps(
        helps_data, meta, filter_method, completeness_method, select_method
    )


def filter_helps(
    helps_data,
    meta,
    filter_method=DEFAULT_FILTER,
    completeness_method=DEFAULT_COMPLETENESS,
    select_method=DEFAULT_SELECTION,
):
    """按扫描点阈值、进样完整性和 QC 优选规则筛选 HELP。

    Args:
        helps_data: Peptide_Long 明细表，每行包含进样、肽段、AUC 和峰检测指标。
        meta: 以 sample_id 为索引的元数据表，role 为 calibration 的行用于计算 QC CV。
        filter_method: HELPS_FILTER_METHODS 中的筛选配置对象，默认使用 p8_7。
        completeness_method: HELPS_COMPLETENESS_METHODS 中的完整性配置对象，默认使用 complete。
        select_method: 完整性筛选后的 QC 优选配置，默认 all。CV 策略要求至少两次有效 QC。

    Returns:
        行为肽段、列为进样的线性 AUC 矩阵（已按最终阈值与优选规则筛选）。

        返回矩阵通过 attrs 挂载两份筛选记录，供审计与绘图复用：

        - ``heavy.attrs["screen"]``：逐肽段的筛选明细（dict 列表），含 valid_runs、
          valid_QC、QC_CV_pct、kept、reason、candidate、selection_reason 等字段，
          可直接转成 DataFrame 逐行核查每条肽段为何保留或被剔除。
        - ``heavy.attrs["HELP_extraction"]``：本组提取的汇总统计（dict），含
          min_scan_points（最终扫描点阈值）、unstable（是否未达标而回退）、
          trials（各阈值尝试记录）、n_candidates（完整性筛选后候选数）、
          n_retained（最终保留数）、rule（完整性规则名）。
    """
    require("Sample" in helps_data.columns, "HELPs 明细表缺少 Sample 列")
    missing = meta.index.difference(helps_data.Sample)
    require(not len(missing), f"HELP 缺少进样: {missing.tolist()}")
    active = helps_data.loc[helps_data.Sample.isin(meta.index)]
    qc = meta.index[meta.role.eq("calibration")]
    # 显式初始化循环内会赋值的变量，并在循环前校验阈值配置，避免空 thresholds 导致未定义。
    require(filter_method.thresholds, "HELP 筛选未配置扫描点阈值")
    heavy = None
    points = None
    acceptable = False
    complete = pd.Series(dtype=bool)
    cv = pd.Series(dtype=float)
    trials = []
    for points in filter_method.thresholds:
        keep = (
            active.Peak_Detection_QC_Flag.eq("PASS")
            & active.N_Common_Transitions.ge(filter_method.min_transitions)
            & active.Peak_Scan_Points.ge(points)
        )
        h = active.loc[keep, ["Sample", "Peptide", "Accurate_AUC"]]
        require(
            not h.duplicated(["Sample", "Peptide"]).any(),
            "Duplicate HELP sample/peptide",
        )
        heavy = h.pivot(
            index="Peptide", columns="Sample", values="Accurate_AUC"
        ).reindex(columns=meta.index)
        # 非正数或非有限的 AUC 置为缺失，并删除整行全为缺失的肽段。
        heavy = heavy.where(np.isfinite(heavy) & heavy.gt(0)).dropna(how="all")
        complete = heavy.notna().all(axis=1)
        # 对应 PACS_norm.py 的 positive_log + linear_cv，直接用线性 AUC 算样本 CV。
        x = heavy.loc[complete, qc]
        cv = 100 * x.std(axis=1, ddof=1) / x.mean(axis=1)
        valid = cv[np.isfinite(cv)]
        n_pass = int(valid.le(filter_method.max_qc_cv).sum())
        # 如果 check_quality 为 False，则不检查完整 HELP 数量和 QC CV，直接接受。
        acceptable = not filter_method.check_quality or (
            int(complete.sum()) >= filter_method.min_complete and n_pass > 0
        )
        trials.append(
            dict(
                min_scan_points=points,
                n_extracted_HELPs=len(heavy),
                n_complete_HELPs=int(complete.sum()),
                n_finite_QC_CV=len(valid),
                n_QC_CV_pass=n_pass,
                min_QC_CV_percent=float(valid.min()) if len(valid) else None,
                acceptable=acceptable,
            )
        )
        if acceptable:
            break
    if not acceptable:
        print(
            "WARNING: HELP 未达到全检数量或 QC CV 要求，使用最后一个阈值并标记不稳定。",
            file=sys.stderr,
        )
    require(heavy is not None and not heavy.empty, "基础筛选后无有效 HELP")
    # 以下统计统一基于最终选定的 heavy，避免依赖循环内残留的中间变量。
    # heavy 的行是最终阈值下 pivot 出的肽段，列已按 meta.index 对齐；补全缺失肽段为 NaN 行。
    all_peptides = pd.Index(sorted(active.Peptide.unique()), name="Peptide")
    matrix = heavy.reindex(all_peptides)
    q = matrix.loc[:, qc]
    complete_qc_cv = 100 * q.std(axis=1, ddof=1) / q.mean(axis=1)
    stats = pd.DataFrame(
        {
            "min_scan_points": points,
            "valid_runs": matrix.count(axis=1),
            "valid_QC": q.count(axis=1),
            "complete_QC_CV_pct": complete_qc_cv,
            "kept": matrix.notna().all(axis=1),
        }
    )
    if not completeness_method.complete_only:
        stats["kept"] = stats.valid_runs.gt(0)
    stats["reason"] = np.select(
        [stats.valid_runs.eq(len(meta)), stats.valid_runs.eq(0)],
        ["complete", "no_valid_AUC"],
        default="incomplete",
    )
    # 仅在确定扫描点阈值和候选集后优选，不影响回退逻辑。
    stats["candidate"] = stats.kept
    stats["QC_CV_pct"] = complete_qc_cv
    eligible = stats.candidate & np.isfinite(stats.QC_CV_pct)
    # matrix 已按肽段名排序，CV 并列时按名称确定顺序。
    stats["QC_CV_rank"] = stats.QC_CV_pct.where(eligible).rank(method="first")
    if select_method.max_qc_cv is not None:
        stats["kept"] = eligible & stats.QC_CV_pct.le(select_method.max_qc_cv)
    elif select_method.top_n is not None:
        stats["kept"] = stats.QC_CV_rank.le(select_method.top_n)
    stats["selection_reason"] = np.select(
        [~stats.candidate, stats.kept, ~eligible],
        ["not_candidate", "kept", "insufficient_QC"],
        default="above_cv_limit" if select_method.top_n is None else "outside_top_n",
    )
    require(stats.candidate.any(), "完整性筛选后 HELP 为空")
    heavy = heavy.loc[stats.index[stats.kept]].copy()
    require(not heavy.empty, "QC 优选后 HELP 为空，请检查有效 QC 数量和优选条件")
    heavy.attrs["screen"] = stats.reset_index().to_dict("records")
    heavy.attrs["HELP_extraction"] = dict(
        min_scan_points=points,
        unstable=not acceptable,
        trials=trials,
        n_candidates=int(stats.candidate.sum()),
        n_retained=len(heavy),
        rule=(
            "all_runs_positive_finite"
            if completeness_method.complete_only
            else "any_valid_run"
        ),
    )
    return heavy


def help_statistics(heavy):
    """按有效进样数降序和 QC CV 升序整理入选肽段，供 CSV 和图表共用。

    Args:
        heavy: processing_helps 返回的线性 AUC 矩阵，包含逐肽段筛选记录。
    Returns:

    """
    screen = pd.DataFrame(heavy.attrs["screen"]).set_index("Peptide")
    return screen.loc[heavy.index, ["valid_runs", "valid_QC", "QC_CV_pct"]].sort_values(
        ["valid_runs", "QC_CV_pct"], ascending=[False, True]
    )


# 测试一下
if __name__ == "__main__":
    import sys
    from pathlib import Path

    from .read_file import read_metadata
    from .files import resolve_file
    from .help_methods import resolve_method

    root = Path(__file__).parent.parent / "input" / "dyf"
    meta = read_metadata(root / "metadata.xlsx")
    helps_file = resolve_file(
        root, "Accurate_Quantification_Report_v4_HELPsTest_filtered.xlsx"
    )

    _, specs = resolve_method("p8_7_complete_all")
    heavy = processing_helps(helps_file, "Peptide_Long", meta, *specs)
    print("HELP 矩阵形状:", heavy.shape, file=sys.stderr)
    print("HELP 提取统计:", heavy.attrs["HELP_extraction"], file=sys.stderr)
    print("逐肽段统计前 5 行:", file=sys.stderr)
    print(help_statistics(heavy).head(5), file=sys.stderr)
