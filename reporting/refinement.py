"""用已留档的同一批联合拟合和同一批真值评估单次测量检出率校正。"""
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from data.simulation import inputs
from metrics.factorial import acceptance
from metrics.scoring import structure
from metrics.stage import evaluate
from models.pacs.coverage import coverage_offset
from .factorial import score_case
from .integrated import pca_plot
from .research import table


def evaluate_dataset(run, root, folder):
    """核对常规输入、还原观测及遮蔽预测，输出配对明细。

    Args:
        run: 未遮蔽的四组消融输出目录。
        root: 对应的模拟目录。
        folder: 本轮独立结果目录。
    """
    y, meta, _, _, cfg = inputs(root)
    data = cfg["data"]
    folder.mkdir(parents=True, exist_ok=True)
    for key in ("metadata", "protein", "features", "help"):
        path = f"data/{key}.csv"
        if (run / path).read_bytes() != (root / path).read_bytes():
            raise ValueError(f"输入不一致 {key}")
    steps = json.loads((run / "config.json").read_text(encoding="utf8"))["options"]["pipelines"]["Both"]
    if steps["normalize"] != "helps-adaptive" or steps["qc_policy"] != "adaptive" or steps["impute"] != "conditional":
        raise ValueError("归档中缺少预定的双项版联合拟合")
    frames = {"Raw": y}
    for arm in ("omicsGMF", "Both"):
        frames[arm] = pd.read_csv(run / arm / "corrected.csv", index_col=0)
    x = frames["Both"]
    study = meta.role.eq("study")
    adjusted = x.copy()
    if not data["repeat"]:
        delta = coverage_offset(x.loc[study], meta.loc[study])
        adjusted.loc[study] -= delta
        groups = meta.loc[study, "biological_group"]
        np.testing.assert_allclose(adjusted.loc[study].groupby(groups).mean(),
                                   x.loc[study].groupby(groups).mean(), atol=1e-9, rtol=0)
        delta.to_csv(folder / "additional_offset.csv")
    adjusted.to_csv(folder / "corrected.csv")
    imputed = pd.read_csv(run / "Both/imputed.csv", index_col=0)
    if not data["repeat"]:
        imputed.loc[study] -= delta
    imputed.to_csv(folder / "imputed.csv")
    frames["Refined"] = adjusted
    real = structure(frames, meta, data["has_biogrp"]).set_index("model")
    analyses = {}
    for name, frame in frames.items():
        key = "filtered" if name == "Raw" else name + "/corrected"
        stats, analyses[key] = evaluate(frame, meta, data, y, folder / "analysis" / key)
        for metric in ("median_qc_cv_pct", "median_study_cv_pct"):
            real.loc[name, metric] = stats[metric]
    real.to_csv(folder / "observed.csv")
    observed = real[["median_qc_cv_pct", "median_study_cv_pct", "asw", "plate_asw"]].astype(float).T
    masks = pd.read_csv(root / "masks/design.csv")
    expected = {(w, r) for w in (0, .25, .5, .75, 1) for r in range(1, 11)}
    if len(masks) != 50 or set(zip(masks.mnar_weight, masks.repeat)) != expected or not masks.case.is_unique:
        raise ValueError("需要五个参数各十轮")
    errors, widths = [], []
    for row in masks.itertuples():
        scores, asw = score_case(root, row.case, refine=True)
        tags = dict(case=row.case, repeat=row.repeat, mnar_weight=row.mnar_weight)
        errors.append(scores.assign(**tags))
        widths.append(asw.assign(**tags))
        if len(errors) % 10 == 0:
            print(folder.name, len(errors), flush=True)
    quality, structure_scores = pd.concat(errors), pd.concat(widths)
    quality.to_csv(folder / "errors.csv", index=False)
    structure_scores.to_csv(folder / "asw.csv", index=False)
    joined = quality.loc[quality.mechanism.eq("ALL")].merge(structure_scores, on=[
        "model", "case", "repeat", "mnar_weight"], validate="one_to_one")
    fields = ["mae_common", "plate_asw"] + (["asw"] if data["has_biogrp"] else [])
    if joined[fields].isna().any().any():
        raise ValueError("有适用的指标未计算")
    means = joined.groupby(["mnar_weight", "model"])[fields + ["coverage"]]
    summary = means.agg(["mean", "std", "count"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(folder / "means_sd.csv")
    simulated = means.mean()[fields].unstack("model").stack(level=0, future_stack=True)
    votes = acceptance(observed, simulated, models=("Both", "Refined"))
    design = "重复测量" if data["repeat"] else "单次测量"
    html = [f"<h2>{folder.name.upper()} {design}</h2>", table(observed), table(simulated)]
    if json.loads((root / "data/audit.json").read_text(encoding="utf8"))["helps"]["unstable"]:
        html.append("<p>重标肽未通过稳定性要求，已使用回退阈值。</p>")
    for group in (["plate", "biological_group"] if data["has_biogrp"] else ["plate"]):
        html.append(pca_plot(folder, {"analyses": analyses}, "corrected", group, ["omicsGMF", "Both", "Refined"]))
    return votes.assign(dataset=folder.name, design=design), "".join(html)


def generate(pairs, dest):
    """汇总既定的 49 项，不按数据集挑选最高分。

    Args:
        pairs: 每个数据集的常规和模拟目录。
        dest: 独立留档目录。
    """
    dest = Path(dest)
    results = [evaluate_dataset(run, root, dest / root.parents[1].name) for run, root in pairs]
    votes = pd.concat([v for v, _ in results])
    votes.to_csv(dest / "votes.csv", index=False)
    panels = []
    for key in ("model", "design", "dataset", "source", "metric"):
        rates = votes.groupby(["model"] if key == "model" else [key, "model"]).win.agg(["sum", "size", "mean"])
        rates["pass_80"] = rates["mean"].ge(.8)
        rates.to_csv(dest / (key + ".csv"))
        panels.append(table(rates))
    header = """<!doctype html><meta charset=utf-8><title>PACS 检出率校正</title>
    <style>body{font:16px/1.6 system-ui;max-width:1280px;margin:3% auto;color:#193749}
    table{width:100%;border-collapse:collapse}td,th{padding:5px;text-align:right;border-bottom:1px solid #dde6ea}
    th{background:#e9f4f3}h2{border-top:3px solid #187e72;padding-top:1em}img{width:100%}</style>
    <h1>单次测量的检出率校正</h1>
    <p>Both 为上轮双项版。Refined 仅对单次测量的 Study 做组内检出率残差校正。重复测量保留原结果。
    使用原蛋白集合、相同 150 份掩码和存档联合拟合。属于开发集复评，不能推断独立队列性能。</p>
    <p>真实 CV 和 ASW 同时比较 Raw 与 omicsGMF。模拟按五档各十轮均值对比 omicsGMF。
    CV、MAE 越低越好，生物 ASW 越高越好，Plate ASW 均值越接近零越好。未定义项不计票。
    sum 为胜项，size 为总项，mean 为胜率。MAE 已加回技术偏移，因此额外校正不会改善原始尺度 MAE。</p>"""
    (dest / "comparison.html").write_text(header + "".join(panels + [h for _, h in results]), encoding="utf8")
    with zipfile.ZipFile(dest / "tables.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in dest.rglob("*.csv"):
            if path.name not in ("corrected.csv", "imputed.csv", "additional_offset.csv"):
                archive.write(path, path.relative_to(dest))
