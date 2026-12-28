"""读取实验快照并分阶段发布指标表与检验表。"""
import json
from itertools import product

import pandas as pd

from data.predictions import load_predictions
from .difference_analysis import compare_groups
from .imputation import compare_predictions
from .normalization import normalization_cv, normalization_density, normalization_summary
from .observed import compare_observed
from .paired_significance import comparison_tests
from .rank_selection import rank_scores, simulation_ranks
from .scoring import summarize, coverage, stage_cv


def observed(run, methods, dest, config):
    """以筛选后矩阵为基线，用相同蛋白和进样比较校正结果。"""
    meta = pd.read_csv(run / "data/metadata.csv", index_col=0)
    if not config["data"].get("has_biogrp", True):
        meta = meta.drop(columns=["biological_group"], errors="ignore")
    raw = pd.read_csv(run / "data/protein.csv", index_col=0)
    frames = {"Raw": raw}
    normalized = {"Raw": raw}
    if not raw.index.equals(meta.index):
        raise ValueError("进样与元数据顺序不一致")
    repeat = config["data"].get("repeat", True)
    stages = {"filtered": summarize(raw, meta, repeat=repeat)}
    for method in methods:
        previous = raw
        steps = config["options"]["pipelines"][method]
        for key, stage in (("normalize", "normalized"), ("correct", "corrected"), ("impute", "imputed")):
            if not steps.get(key):
                continue
            matrix = pd.read_csv(run / method / f"{stage}.csv", index_col=0)
            if not matrix.index.equals(raw.index) or not matrix.columns.equals(raw.columns):
                raise ValueError(f"{method} {stage} 矩阵轴与原始数据不一致")
            stats = summarize(matrix, meta, repeat=repeat, observed=raw.notna())
            if stage == "normalized":
                normalized[method] = matrix
            if stage == "imputed":
                stats.update(coverage(previous, matrix, meta))
            else:
                frames[method] = matrix
            stages[f"{method}/{stage}"] = stats
            previous = matrix
    if 'biological_group' in meta:
        compare_groups(frames, meta, dest)
    signals, cv, scores = compare_observed(frames, meta)
    signals.to_csv(dest / "qc_log2.csv")
    cv.to_csv(dest / "qc_cv.csv")
    scores.to_csv(dest / "pca.csv")
    summary = pd.DataFrame.from_dict(stages, orient="index").rename_axis("stage")
    summary.to_csv(dest / "stages.csv")
    if config["options"].get("rank") == "auto":
        ranks = [rank_scores(run / name, name) for name in methods
                 if config["options"]["pipelines"][name].get("correct")]
        if ranks:
            pd.concat(ranks).to_csv(dest / "rank_selection.csv", index=False)
    if len(normalized) > 1:
        norm_cv = normalization_cv(normalized, meta.role.eq("calibration"))
        norm_cv.to_csv(dest / "normalization_cv.csv")
        normalization_summary(norm_cv).to_csv(dest / "normalization_cv_summary.csv")
        normalization_density(normalized, meta).to_csv(dest / "normalization_density.csv", index=False)
    if len(summary) > 1:
        stage_cv(summary).to_csv(dest / "stage_cv.csv", index=False)


def benchmark(root, dest):
    """在相同人工缺失位计算每轮误差，散点预览按轮等量抽样。"""
    design = pd.read_csv(root / "masks/design.csv")
    spec = json.loads((root / "simulation.json").read_text(encoding="utf8"))
    expected = set(product(spec["mnar"], range(1, spec["repeats"] + 1)))
    if (design.empty or not design.case.is_unique or len(design) != len(expected)
            or set(zip(design.mnar_weight, design.repeat)) != expected):
        raise ValueError("模拟掩码清单与实验设计不一致")
    rows, samples, ranks = [], [], []
    for row in design.itertuples():
        y, _, mask, records, cfg = load_predictions(root, row.case, ["PACS3"])
        if cfg["options"]["rank"] == "auto":
            ranks.append(simulation_ranks(root, row))
        errors, common = compare_predictions(row, y, mask, records)
        rows.extend(errors)
        samples.append(common.sample(min(400, len(common)), random_state=0).assign(case=row.case))
    pd.DataFrame(rows).to_csv(dest / "imputation.csv", index=False)
    if ranks:
        pd.DataFrame(ranks).to_csv(dest / "imputation_ranks.csv", index=False)
    pd.concat(samples).to_csv(dest / "scatter.csv", index=False)


def statistics(dest, simulation):
    """以板为交换单位检验 QC，以掩码为配对单位检验同一权重的 MAE。"""
    signals = pd.read_csv(dest / "qc_log2.csv", index_col=0)
    imputation = pd.read_csv(dest / "imputation.csv") if simulation else None
    comparison_tests(signals, imputation).to_csv(dest / "tests.csv", index=False)
