"""从保存的掩码、模型输入和原生预测复核一次插补实验，无须重新拟合。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.files import require
from simulation.sim_imputation import read_mask
from metrics.scoring import prediction_bias, errors, restore_scale, structure


def _matrix(path):
    """读取进样 × 蛋白结果矩阵，保留进样标识符。"""
    table = pd.read_csv(path, index_col=0)
    table.index = table.index.astype(str)
    return table


def _check_case(root, y, meta, mask, cfg, scores, widths):
    """检查各方法看到的输入和重新计算的三个指标。

    Args:
        root: 当前轮次路径。
        y: 遮蔽前的真值矩阵，meta 为同序元数据。
        mask: 本轮人工缺失编码，cfg 为运行配置。
        scores: 保存的误差与覆盖率，widths 为保存的 ASW。
    """
    masked = y.mask(mask.ne(0))
    study = meta.role.eq("study")
    raw, filled = {}, {}
    for name, steps in cfg["options"]["pipelines"].items():
        if steps["impute"] in ("joint-imputation", "conditional"):
            base = root / name / "pacs"
            inputs = _matrix(base / "inputs/protein.csv").T
            native = base / "fit/primary"
            predictions = _matrix(native / "study_imputed.csv")
        else:
            native = root / name / "omicsGMF"
            inputs = _matrix(native / "matrix.csv")
            predictions = _matrix(native / "predicted.csv").loc[study]
        offsets = _matrix(native / "technical_offsets.csv")
        if steps.get("normalize") == "center-median":
            # R 接收中位数中心化后的矩阵，复核时同步加回进样偏移。
            centers = masked.median(axis=1)
            shift = centers - centers.median()
            inputs = inputs.add(shift, axis=0)
            offsets = offsets.add(shift, axis=0)
        pd.testing.assert_frame_equal(inputs, masked, check_names=False, rtol=0, atol=1e-8)
        raw[name] = restore_scale(masked.loc[study], predictions, offsets.loc[study]).reindex(y.index)
        filled[name] = predictions.reindex(y.index)
    expected = errors(y, mask, raw)
    expected_asw = structure(filled, meta, cfg["data"].get("has_biogrp", True))
    for actual, reference in [(scores, expected), (widths.fillna({"asw_note": ""}), expected_asw)]:
        compare = actual[reference.columns].reset_index(drop=True)
        reference = reference.where(reference.notna(), np.nan)
        pd.testing.assert_frame_equal(compare, reference, check_dtype=False, rtol=1e-7, atol=1e-8)
    return prediction_bias(y, mask, raw)


def check(source):
    """逐轮复查所有掩码和已完成拟合，支持只生成掩码的目录。

    Args:
        source: output 下单个插补实验的时间戳目录。
    """
    root = Path(source)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    spec = json.loads((root / "simulation.json").read_text(encoding="utf8"))
    y = _matrix(root / "data/protein.csv").iloc[:, :spec.get("protein_limit")]
    meta = _matrix(root / "data/metadata.csv")
    design = pd.read_csv(root / "masks/design.csv")
    require(len(design) == len(spec["mnar"]) * spec["repeats"] and design.case.is_unique,
            "掩码设计不完整或重复")
    study = meta.role.eq("study")
    observed = int(y.loc[study].count().sum())
    n = 0
    bias = []
    completed = {f.name for f in root.glob("mask_*") if f.is_dir()}
    if completed:
        scores = pd.read_csv(root / "errors.csv")
        widths = pd.read_csv(root / "asw.csv")
        require(completed == set(scores.case) == set(widths.case) and completed <= set(design.case),
                "拟合目录和指标表不一致")
    for row in design.itertuples(index=False):
        mask = read_mask(root / "masks", row.case, y, meta)
        counts = np.bincount(mask.to_numpy().ravel(), minlength=3)
        require((counts[1], counts[2], observed) == (row.mcar_count, row.mnar_count, row.observed)
                and np.isclose(row.actual_rate, (counts[1]+counts[2])/observed),
                f"{row.case} 遮蔽数量不一致")
        if row.case in completed:
            records = _check_case(root / row.case, y, meta, mask, cfg, scores[scores.case.eq(row.case)],
                                  widths[widths.case.eq(row.case)])
            bias.extend(dict(case=row.case, mnar_weight=row.mnar_weight, repeat=row.repeat, **r)
                        for r in records)
            n += 1
    print(root, "掩码通过", len(design), "拟合复核通过", n)
    return pd.DataFrame(bias)
