"""汇总四组配对消融的全量指标和可追溯验收明细。"""
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from simulation.factorial import ARMS
from data.simulation import inputs
from metrics.factorial import acceptance, compare_case, contrasts
from metrics.scoring import structure
from data.predictions import load_predictions
from verification.results import check
from .integrated import mask_overlap, pca_plot
from .research import stage_summary, table
from .summary import load


def score_case(root, case, *, refine=False, validation=False):
    """由落盘预测还原每种方法的相同真值位置，排除自然缺失。

    Args:
        root: 参考模型运行目录。
        case: 掩码编号。
        refine: 复用双项版预测，额外评估单次测量的检出率修正。
        validation: 在独立生成的掩码上比较第三版、上一版及未收缩的检出修正。
    """
    cfg = inputs(root)[-1]
    tested = ["Both"] if refine else ARMS
    if validation:
        tested = ["PACS3"] if cfg["data"]["repeat"] else ["PACS3", "Both", "Fixed3"]
    y, meta, mask, records, cfg = load_predictions(root, case, tested)
    observed = y.mask(mask.ne(0))
    missing = observed.isna().to_numpy()
    predictions = {"omicsGMF": records["omicsGMF"]}
    for arm in tested:
        frame, offsets, joint, original_values = records[arm]
        predictions[arm] = frame, offsets
        if validation and arm == "PACS3":
            original = joint.to_numpy(copy=True)
            original[missing] = original_values
            previous = pd.DataFrame(original, index=observed.index, columns=y.columns)
            predictions["Unscaled"] = previous, offsets
            if cfg["data"]["repeat"]:
                predictions["Refined"] = previous, offsets
        elif validation and arm == "Fixed3":
            continue
        elif refine or validation:
            from models.pacs.coverage import coverage_offset
            frame = predictions[arm][0]
            if cfg["data"]["repeat"]:
                predictions["Refined"] = frame, offsets
            else:
                delta = coverage_offset(frame.where(observed.notna()), meta)
                predictions["Refined"] = frame - delta, offsets + delta
                if validation:
                    del predictions[arm]
                np.testing.assert_allclose((frame - delta) + (offsets + delta), frame + offsets,
                                           rtol=0, atol=1e-8)
        else:
            predictions[arm + "_Joint"] = joint, offsets
    return compare_case(y, meta, mask, predictions, cfg["data"]["has_biogrp"])


def simulations(root, dest):
    """复算每轮 MAE、覆盖率和 ASW，保存重复间标准差及配对效应。

    Args:
        root: 配对模拟目录。
        dest: 当前数据集的表格目录。
    """
    masks = pd.read_csv(root / "masks/design.csv")
    spec = json.loads((root / "simulation.json").read_text(encoding="utf8"))
    required = {(w, r) for w in spec["mnar"] for r in range(1, spec["repeats"] + 1)}
    if not masks.case.is_unique or len(masks) != len(required) or set(zip(masks.mnar_weight, masks.repeat)) != required:
        raise ValueError("模拟设计不完整或存在重复")
    errors, widths = [], []
    for row in masks.itertuples():
        scores, asw = score_case(root, row.case)
        tags = dict(case=row.case, mnar_weight=row.mnar_weight, repeat=row.repeat)
        errors.append(scores.assign(**tags))
        widths.append(asw.assign(**tags))
        if len(errors) % 10 == 0:
            print(root.parents[1].name, "复核掩码", len(errors), flush=True)
    quality, structure_scores = pd.concat(errors), pd.concat(widths)
    quality.to_csv(dest / "errors.csv", index=False)
    structure_scores.to_csv(dest / "asw.csv", index=False)
    mask_overlap(root).to_csv(dest / "overlap.csv", index=False)
    masks.to_csv(dest / "masks.csv", index=False)
    keys = ["case", "mnar_weight", "repeat", "model"]
    paired = quality.loc[quality.mechanism.eq("ALL")].merge(structure_scores, on=keys, validate="one_to_one")
    fields = ["mae_common", "coverage", "asw", "plate_asw"]
    summary = paired.groupby(["mnar_weight", "model"])[fields].agg(["mean", "std", "count"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(dest / "means_sd.csv")
    primary = paired.loc[~paired.model.str.endswith("_Joint")]
    effects = []
    for key in fields:
        wide = primary.pivot(index=["mnar_weight", "repeat"], columns="model", values=key)
        effects.append(contrasts(wide).assign(metric=key).reset_index())
    pd.concat(effects).to_csv(dest / "paired_effects.csv", index=False)
    return paired


def observed(run, root, dest):
    """核对消融条件，计算未遮蔽观测上的结构指标和 CV。

    Args:
        run: 未遮蔽的常规输出目录。
        root: 参考模拟目录。
        dest: 当前数据集的表格目录。
    """
    check(run)
    result, base = load(run)
    y, meta, _, _, cfg = inputs(root)
    model_cfg = json.loads((base / "config.json").read_text(encoding="utf8"))
    if cfg["data"] != model_cfg["data"] or any(cfg["options"][k] != model_cfg["options"][k] for k in ("seed", "rank")):
        raise ValueError("真实与模拟的实验声明、秩或种子不同")
    for name in ("metadata", "protein", "help", "features"):
        path = f"data/{name}.csv"
        if (base / path).read_bytes() != (root / path).read_bytes():
            raise ValueError(f"{name} 的真实与模拟输入不同")
    frames = {"Raw": y}
    for arm, (variant, weight) in ARMS.items():
        steps = result["pipelines"][arm]
        if (steps["normalize"], steps["qc_policy"]) != (variant, weight):
            raise ValueError(f"{arm} 的消融配置不一致")
        penalties = pd.read_csv(base / arm / "pacs/fit/primary/penalties.csv")
        if not penalties.delta_ridge.eq(32).all() or (weight == "fixed" and not penalties.qc_weight.eq(16).all()):
            raise ValueError("权重或岭惩罚未按设计执行")
    for a, b in (("Base", "Weight"), ("Features", "Both")):
        if (base / a / "normalized.csv").read_bytes() != (base / b / "normalized.csv").read_bytes():
            raise ValueError("调整 QC 权重改变了归一化输出")
    for model in [*ARMS, "omicsGMF"]:
        frames[model] = pd.read_csv(base / model / "corrected.csv", index_col=0)
    scores = structure(frames, meta, cfg["data"]["has_biogrp"]).set_index("model")
    for name in frames:
        key = "filtered" if name == "Raw" else name + "/corrected"
        for metric in ("median_qc_cv_pct", "median_study_cv_pct"):
            scores.loc[name, metric] = result["metrics"][key][metric]
    scores.to_csv(dest / "observed.csv")
    wide = scores[["median_qc_cv_pct", "median_study_cv_pct", "asw", "plate_asw"]].astype(float).T
    contrasts(wide).to_csv(dest / "observed_effects.csv")
    return wide, result


def generate(pairs, dest):
    """分别给出重复与单次测量的验收比例，未定义指标不计入分母。

    Args:
        pairs: 常规目录和模拟目录的配对列表。
        dest: 统一留档目录。
    """
    dest = Path(dest)
    tables = dest / "tables"
    votes, sections = [], []
    for run, root in pairs:
        name = root.parents[1].name
        folder = tables / name
        folder.mkdir(parents=True, exist_ok=True)
        real, result = observed(run, root, folder)
        design = "重复测量" if result["audit"]["repeat"] else "单次测量"
        paired = simulations(root, folder)
        means = paired.groupby(["mnar_weight", "model"])[["mae_common", "asw", "plate_asw"]].mean()
        primary = means.loc[(slice(None), [*ARMS, "omicsGMF"]), :]
        sim = primary.unstack("model").stack(level=0, future_stack=True)
        vote = acceptance(real, sim).assign(dataset=name, design=design)
        votes.append(vote)
        sections += [f"<h2>{name.upper()} {design}</h2>"]
        if result["audit"]["helps"]["unstable"]:
            sections.append("<p>重标肽筛选未达稳定性要求，已回退阈值。</p>")
        sections += ["<h3>真实数据 CV 为百分数</h3>", table(real),
                     "<h3>配对主效应 负值表示指标下降</h3>", table(contrasts(real)),
                     "<h3>模拟插补 各参数的重复均值</h3>", table(sim),
                     "<h3>MAE 主效应与交互作用</h3>", table(contrasts(means.mae_common.unstack())),
                     "<details><summary>有无检出概率修正的各项均值</summary>", table(means), "</details>",
                     "<details><summary>各阶段 PCA 与差异分析</summary>", stage_summary(run, result, folder)]
        for group in (["plate", "biological_group"] if result["audit"]["has_biogrp"] else ["plate"]):
            sections.append(pca_plot(run, result, "corrected", group, list(result["pipelines"])))
        sections.append("</details>")
    all_votes = pd.concat(votes)
    all_votes.to_csv(tables / "votes.csv", index=False)
    panels = []
    for keys in (["model"], ["design", "model"], ["dataset", "model"], ["source", "model"]):
        rates = all_votes.groupby(keys).win.agg(["sum", "size", "mean"])
        rates["pass_80"] = rates["mean"] >= .8
        rates.to_csv(tables / ("_".join(keys) + ".csv"))
        panels.append(table(rates))
    header = """<!doctype html><meta charset=utf-8><title>HELPS × QC 消融</title>
    <style>body{font:16px/1.6 system-ui;max-width:1360px;margin:3% auto;color:#183b50}
    table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:5px;text-align:right;border-bottom:1px solid #dde6ea}
    th{background:#e9f4f3}h2{border-top:3px solid #187e72;padding-top:1em}img{width:100%}summary{cursor:pointer;color:#187e72}</style>
    <h1>HELPS 特征 × QC 权重 两因素消融</h1>
    <p>Base 为原 HELPS 和固定权重，Features 仅增强特征，Weight 仅调整权重，Both 同时启用。四组 Δβ 岭惩罚均为 32。
    所有 PACS 组采用相同检出概率修正，后缀 _Joint 为同一次拟合的修正前预测。omicsGMF 采用中位数归一化。</p>
    <p>每项真实指标须同时优于 Raw 和 omicsGMF。每档模拟的共同预测 MAE 和 ASW 以重复均值比较 omicsGMF。
    CV、MAE 越低越好，生物 ASW 越高越好，Plate ASW 均值越接近零越好。平局不计胜，缺项不计票。
    PCA、差异蛋白数和覆盖率只作诊断。主效应为另一因素两水平上的平均差，交互为差中之差。
    训练 QC 参与校正，不能替代独立验证。ASW 仅用共同完整的 Study 蛋白。sum 为胜项，size 为总项，mean 为胜率。</p>
    <h2>总计、测量设计、数据集、真实及模拟分项</h2>"""
    (dest / "comparison.html").write_text(header + "".join(panels + sections), encoding="utf8")
    with zipfile.ZipFile(dest / "tables.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in tables.rglob("*.csv"):
            archive.write(path, path.relative_to(tables))
