"""用冻结运行复核两条流程的校正、覆盖率和配对误差，不调用模型。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from data.predictions import load_predictions
from metrics.scoring import linear_cv_pct, restore_scale, structure
from pipeline.workflow import verify_simulation


def observed(run, cfg):
    """按共同完整位置和对照可拟合范围独立汇总常规实验。"""
    def read(key):
        """按原始行列顺序读取实验矩阵。"""
        return pd.read_csv(run / key, index_col=0)

    meta = read("data/metadata.csv")
    raw = read("data/protein.csv")
    methods = ("PACS3", "omicsGMF")
    matrices = {"Raw": raw}
    qc = meta.role.eq("calibration")
    complete = raw.loc[qc].notna().all()
    support = read("omicsGMF/omicsGMF/support.csv").keep
    assert support.index.equals(raw.columns)
    for method in methods:
        corrected = read(f"{method}/corrected.csv")
        assert corrected.isna().equals(raw.isna())
        matrices[method] = corrected
    scores = structure(matrices, meta, cfg["data"]["has_biogrp"])
    rows = []
    for name, matrix in matrices.items():
        row = dict(dataset=run.parent.name, model=name, plates=meta.plate.nunique(),
                   proteins=len(support), supported=int(support.sum()), qc_complete=int(complete.sum()),
                   qc_supported=int((complete & support).sum()))
        for key, selected in [("all", complete), ("supported", complete & support)]:
            row[key + "_cv_pct"] = linear_cv_pct(matrix.loc[qc, selected]).median()
        if name != "Raw":
            norm = read(f"{name}/normalized.csv")
            row["normalized_cv_pct"] = linear_cv_pct(norm.loc[qc, complete]).median()
            imputed = read(f"{name}/imputed.csv")
            before = raw.loc[~qc].isna()
            row["native_fill_rate"] = (before & imputed.loc[~qc].notna()).sum().sum() / before.sum().sum()
        rows.append(row)
    return pd.DataFrame(rows).merge(scores, on="model", validate="one_to_one")


def paired(sim, paper, dataset):
    """从每轮掩码重建共同支持，分开报告可预测比例和共同位置的误差。"""
    scores = pd.read_csv(paper / "imputation.csv")
    scores = scores[scores.mechanism == "ALL"].set_index(["case", "method"])
    design = pd.read_csv(sim / "masks/design.csv")
    assert design.case.is_unique and len(design) == 50
    rows = []
    for case in design.itertuples():
        truth, _, mask, saved, _ = load_predictions(sim, case.case, ["PACS3"])
        masked = truth.mask(mask.ne(0))
        pick = mask.to_numpy() > 0
        target = truth.to_numpy()[pick]
        assert len(target) == case.mcar_count + case.mnar_count
        preds = {k: restore_scale(masked, *v[:2]).to_numpy()[pick] for k, v in saved.items()}
        common = np.isfinite(preds["PACS3"]) & np.isfinite(preds["omicsGMF"])
        for method, pred in preds.items():
            error = pred[common] - target[common]
            ref = scores.loc[(case.case, method)]
            assert ref.common_n == common.sum() and ref.masked == len(target)
            assert ref.mnar_weight == case.mnar_weight and ref["repeat"] == case.repeat
            mae, rmse = np.abs(error).mean(), np.sqrt(np.mean(error**2))
            pearson = np.corrcoef(pred[common], target[common])[0, 1]
            np.testing.assert_allclose([mae, rmse, pearson], ref[["mae", "rmse", "pearson"]].to_numpy(float))
            rows.append(dict(dataset=dataset, case=case.case, weight=case.mnar_weight, method=method,
                             masked=len(target), common=int(common.sum()), coverage=np.isfinite(pred).mean(),
                             mae=mae, rmse=rmse, pearson=pearson))
        if len(rows) % 20 == 0:
            print(dataset, len(rows)//2, flush=True)
    return pd.DataFrame(rows)


def audit(output=Path("output"), report=Path("report")):
    """对指定版本输出逐轮明细、观察值和跨数据集校正后的探索性检验。"""
    dest = report / "audit/omicsGMF"
    dest.mkdir(parents=True, exist_ok=True)
    results, trials, tests = [], [], []
    for run in sorted((output / "validation").glob("*/20261226_143920_213338")):
        dataset = run.parent.name
        cfg = json.loads((run / "config.json").read_text(encoding="utf8"))
        sim = run.parent / "imputation/20261226_143530_555619"
        paper = report / "paper/validation" / run.name / dataset / "PACS3-omicsGMF" / sim.name
        verify_simulation(run, sim, cfg)
        results.append(observed(run, cfg))
        data = paired(sim, paper, dataset)
        data.to_csv(dest / f"{dataset}_masks.csv", index=False)
        trials.append(data)
        test = pd.read_csv(paper / "tests.csv")
        tests.append(test.assign(dataset=dataset))
    assert len(results) == 3
    observed_rows = [record for frame in results for record in frame.to_dict("records")]
    pd.DataFrame(observed_rows).to_csv(dest / "observed.csv", index=False)
    combined = pd.concat(trials)
    summary = combined.groupby(["dataset","weight","method"])[["mae","rmse","pearson","coverage"]].mean()
    summary.to_csv(dest / "by_weight.csv")
    combined.groupby(["dataset","method"])[["mae","rmse","pearson","coverage"]].mean().to_csv(dest / "overall.csv")
    checks = pd.concat(tests, ignore_index=True)
    checks["q_all_24"] = false_discovery_control(checks.p.to_numpy(), method="bh")
    checks.to_csv(dest / "tests.csv", index=False)
