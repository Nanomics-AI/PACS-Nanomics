"""不调用算法，从落盘矩阵独立核对指标、绘图输入和阶段约束。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.files import require
from data.verify import verify
from metrics.scoring import coverage, summarize
from data.results import analysis_root, load


def check(manifest):
    """复核单次结果。

    Args:
        manifest: 运行目录、数据集目录或结果清单。
    """
    result, root = load(manifest)
    report = analysis_root(root)
    # 常规实验清单可独立于旧报告保存，显式登记的分析目录仍须完整。
    has_tables = (report / "metrics.csv").is_file()
    for rel in result["files"]:
        if rel.startswith(("analysis/", "plate_validation/", "data/figures/", "metrics.csv")):
            if not has_tables:
                continue
            base = report
        else:
            base = root
        require((base / rel).exists(), f"缺少 {base / rel}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))["data"]
    meta = pd.read_csv(root / "data/metadata.csv", index_col=0, dtype={"material_id": str})
    protein = root / "data/protein.csv"
    if not protein.exists() and "data/filtered.csv" in result["files"]:
        protein = root / "data/filtered.csv"
    initial = pd.read_csv(protein, index_col=0)
    require(initial.index.equals(meta.index), "进样顺序不一致")
    qc = meta.role.eq("calibration")
    latest = {}
    stages = result["metrics"]
    if has_tables:
        table = pd.read_csv(report / "metrics.csv", index_col=0)
        require(list(table.index) == list(stages), "阶段清单不一致")
    elif "analysis_dir" in result:
        raise ValueError(f"缺少阶段表 {report / 'metrics.csv'}")
    if not stages:
        stages = {"filtered": {}}
        for name, steps in result["pipelines"].items():
            for key, stage in (("normalize", "normalized"), ("correct", "corrected"), ("impute", "imputed")):
                if steps.get(key):
                    stages[f"{name}/{stage}"] = {}
    for key, expected in stages.items():
        matrix = initial
        previous = initial
        if key != "filtered":
            name, stage = key.split("/")
            previous = latest.get(name, initial)
            matrix = pd.read_csv(root / (key + ".csv"), index_col=0)
            verify(previous, matrix, imputed=stage == "imputed")
            if stage == "imputed":
                pd.testing.assert_frame_equal(previous.loc[qc], matrix.loc[qc], check_names=False)
            latest[name] = matrix
        actual = summarize(matrix, meta, repeat=cfg.get("repeat", True), observed=initial.notna())
        if key.endswith("/imputed"):
            actual.update(coverage(previous, matrix, meta))
        for field, target in expected.items():
            for value in ([actual[field], table.loc[key, field]] if has_tables else [actual[field]]):
                ok = pd.isna(value) if target is None else (
                    pd.notna(value) and np.isclose(value, target, atol=1e-8, rtol=0))
                require(ok, f"{key} {field} 不一致")
        info = result.get("analyses", {}).get(key)
        if has_tables and info is not None:
            folder = report / "analysis" / key
            if info["variance_pct"]:
                scores = pd.read_csv(folder / "pca.csv", index_col=0)
                require(scores.index.equals(meta.index), f"{key} PCA 进样不一致")
            require((folder / "repeat_cv.csv").exists() == cfg.get("repeat", True),
                    f"{key} 重复分析与声明不符")
            require((folder / "differential.csv").exists() == ("diff_skip" not in info),
                    f"{key} 差异分析与清单不符")
            if not cfg.get("has_biogrp", True):
                require("diff_skip" in info, f"{key} 无分组不应做组间检验")
    print(result["dataset"], result["run"], "通过")
