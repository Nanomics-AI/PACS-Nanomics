"""独立插补实验。每轮重新拟合，两条算法线共用一份遮蔽后的输入。"""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import pandas as pd

from data.files import require, save
from metrics.scoring import errors, restore_scale, structure
from simulation.sim_imputation import read_mask, simulate
from models.stages import execute, parse_steps


def evaluate_case(tables, cfg, options, mask, folder):
    """对同一份遮蔽输入运行各模型，保存误差和结构指标。

    Args:
        tables: 预处理四元组，元数据遵守分组声明。
        cfg: 数据集声明。
        options: 流程 YAML，需包含完整的原生插补流程。
        mask: 本轮机制编码矩阵。
        folder: 独立输出目录。
    """
    y, meta, helps, features = tables
    require(not mask.loc[meta.role.ne("study")].to_numpy().any(), "不允许遮蔽 QC")
    masked = y.mask(mask.ne(0))
    folder.mkdir(parents=True)
    filled, raw = {}, {}
    for name, steps in options["pipelines"].items():
        norm, correction, impute = parse_steps(steps)
        require((correction == "joint-normalization" and impute in ("joint-imputation", "conditional"))
                or (norm in (None, "center-median") and correction == impute == "omicsGMF"),
                "遮蔽评估需要可还原技术偏移的完整联合插补流程")
        root = folder / name
        print(folder.name, name, flush=True)
        inputs = masked.copy(), meta, helps, features
        for stage, matrix in execute(inputs, steps, options, root):
            if stage == "imputed":
                filled[name] = matrix
        files = [*root.glob("*/technical_offsets.csv"), *root.glob("*/fit/primary/technical_offsets.csv")]
        require(len(files) == 1, f"{name} 缺少唯一的技术偏移表")
        offsets = pd.read_csv(files[0], index_col=0)
        if parse_steps(steps)[0] == "center-median":
            # R 只报告板偏移，遮蔽位置也要加回每次进样的中位数偏移。
            med = masked.median(axis=1)
            offsets = offsets.add(med - med.median(), axis=0)
        raw[name] = restore_scale(masked, filled[name], offsets)
    quality = errors(y, mask, raw)
    asw = structure(filled, meta, cfg.get("has_biogrp", True))
    quality.to_csv(folder / "errors.csv", index=False)
    asw.to_csv(folder / "asw.csv", index=False)
    return quality, asw


def benchmark(tables, cfg, options, spec, out, *, masks_only=False, cases=None):
    """生成论文设计的所有掩码，可只拟合指定轮次。

    Args:
        tables: 同一数据集的预处理四元组。
        cfg: 该数据集的元数据声明。
        options: 统一算法配置。
        spec: 模拟配置。
        out: 该数据集的实验目录。
        masks_only: 只生成掩码及抽样统计。
        cases: 仅拟合指定的 case 列表，默认全部。
    """
    y, meta, _, _ = tables
    out = Path(out)
    if "protein_limit" in spec:
        limit = spec["protein_limit"]
        require(type(limit) is int and limit >= 3, "protein_limit 需为至少 3 的整数")
        y = y.iloc[:, :limit]
        features = tables[3]
        tables = y, meta, tables[2], None if features is None else features.loc[y.columns]
    save(out / "simulation.json", spec)
    design = simulate(y, meta, spec, out / "masks")
    if masks_only:
        return
    require(bool(options["pipelines"]), "至少需要一种插补方法")
    if cases:
        require(set(cases) <= set(design.case), "指定的 case 不在模拟设计中")
        design = design[design.case.isin(cases)]
    scores, widths = [], []
    workers = spec.get("workers", 1)
    require(type(workers) is int and workers > 0, "并发轮数必须为正整数")

    def fit_case(row):
        """只在当前轮次目录拟合，汇总由主线程按设计顺序完成。"""
        mask = read_mask(out / "masks", row.case, y, meta)
        return evaluate_case(tables, cfg, options, mask, out / row.case)

    # 先覆盖所有机制的首轮。独立上下文保留当前命令指定的 R 和 Python 路径。
    rows = list(design.sort_values(["repeat", "case"]).itertuples(index=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(copy_context().run, fit_case, row) for row in rows]
        for row, task in zip(rows, tasks):
            result, asw = task.result()
            tags = dict(case=row.case, repeat=row.repeat, mnar_weight=row.mnar_weight)
            scores.append(result.assign(**tags))
            widths.append(asw.assign(**tags))
            # 耗时较长，逐轮保留已完成结果。
            pd.concat(scores).to_csv(out / "errors.csv", index=False)
            pd.concat(widths).to_csv(out / "asw.csv", index=False)
    for frames, keys, cols, name in [
        (scores, ["model", "mnar_weight", "mechanism"], ["mae", "mae_common", "coverage"], "errors"),
        (widths, ["model", "mnar_weight"], ["asw", "plate_asw"], "asw"),
    ]:
        data = pd.concat(frames)
        data[cols] = data[cols].apply(pd.to_numeric)
        stats = data.groupby(keys)[cols].agg(["mean", "std", "count"])
        stats.columns = ["_".join(pair) for pair in stats.columns]
        stats.to_csv(out / f"{name}_summary.csv")
