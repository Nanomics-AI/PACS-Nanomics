"""离线展示任意数量的联合流程，逐组保存差异统计。"""
from html import escape
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from metrics.scoring import linear_cv_pct
from verification.imputation import check
from verification.results import check as check_stages
from .integrated import pca_plot
from .summary import analysis_root, load


def table(frame):
    """生成适合横向比较的数值表。

    Args:
        frame: 行标签已整理的汇总表。
    """
    return frame.to_html(float_format=lambda x: f"{x:.4f}", na_rep="—", border=0)


def stage_summary(root, result, dest):
    """汇总原始和各阶段 CV、主成分、差异蛋白计数。

    Args:
        root: 常规输出目录。
        result: 完整阶段结果。
        dest: 当前数据集的表格目录。
    """
    stages = pd.read_csv(analysis_root(root) / "metrics.csv", index_col=0)
    pairs = []
    for key, details in result["analyses"].items():
        if details.get("variance_pct"):
            stages.loc[key, ["PC1_pct", "PC2_pct"]] = details["variance_pct"][:2]
        path = analysis_root(root) / "analysis" / key / "differential.csv"
        if path.exists():
            frame = pd.read_csv(path)
            for (ref, group), block in frame.groupby(["reference", "comparison"]):
                passed = block.fdr.lt(.05)
                pairs.append(dict(stage=key, reference=ref, comparison=group,
                                  tested=block.fdr.notna().sum(), significant=passed.sum(),
                                  strong=(passed & block.log2FC.abs().ge(1)).sum()))
    stages.to_csv(dest / "stages.csv")
    html = table(stages[["median_qc_cv_pct", "median_study_cv_pct", "PC1_pct", "PC2_pct", "fill_pct"]])
    if pairs:
        counts = pd.DataFrame(pairs)
        counts.to_csv(dest / "differential.csv", index=False)
        html += "<details><summary>各组对差异蛋白数 significant 为 FDR &lt; 0.05，strong 另要求 |log₂FC| ≥ 1</summary>"
        html += table(counts.set_index(["reference", "comparison", "stage"]).sort_index()) + "</details>"
    return html


def dataset(ablation, run, sim, dest):
    """验证输入和预测可比性后生成单个数据集的图表。

    Args:
        ablation: 含留板验证的归一化目录。
        run: 真实数据的完整拟合目录。
        sim: 使用同一批数据的模拟插补目录。
        dest: 报告表格根目录。
    """
    result, root = load(run)
    norm, base = load(ablation)
    name = result["dataset"]
    if name != norm["dataset"] or name != sim.parents[1].name:
        raise ValueError("三次运行的数据集名称不一致")
    for filename in ("metadata.csv", "protein.csv", "help.csv", "features.csv"):
        files = [folder / "data" / filename for folder in (base, root, sim)]
        if any(f.exists() for f in files) and len({f.read_bytes() for f in files}) != 1:
            raise ValueError(f"实验输入不一致 {filename}")
    cfg = json.loads((sim / "config.json").read_text(encoding="utf8"))
    actual = json.loads((root / "config.json").read_text(encoding="utf8"))
    if cfg != actual:
        raise ValueError("模拟与常规实验配置不同")
    check_stages(base)
    check_stages(root)
    bias = check(sim)
    folder = dest / name
    folder.mkdir(parents=True, exist_ok=True)
    bias.to_csv(folder / "bias.csv", index=False)
    blocks = [f"<h2>{escape(name.upper())}</h2>"]
    if result["audit"]["helps"]["unstable"]:
        blocks.append("<p class='warning'>重标肽未达到预设完整性或稳定性标准，按回退阈值保留，结果需谨慎解释。</p>")
    validation = analysis_root(base) / "plate_validation"
    folds = pd.read_csv(validation / "folds.csv")
    folds.to_csv(folder / "folds.csv", index=False)
    held = pd.read_csv(validation / "heldout.csv", index_col="method")
    raw = pd.read_csv(base / "data/protein.csv", index_col=0)
    meta = pd.read_csv(base / "data/metadata.csv", index_col=0)
    qc = raw.loc[meta.role.eq("calibration")]
    for method, row in held.iterrows():
        predicted = pd.read_csv(validation / f"{method}_heldout.csv", index_col=0)
        pd.testing.assert_frame_equal(predicted.isna(), qc.isna())
        cv = linear_cv_pct(predicted.dropna(axis=1)).median()
        np.testing.assert_allclose(cv, row.heldout_qc_cv_pct, atol=1e-8, rtol=0)
    scores = pd.read_csv(analysis_root(base) / "metrics.csv", index_col=0)
    by_method = {steps["normalize"]: model for model, steps in norm["pipelines"].items()}
    # 阶段入口必须产生一致的归一化输出，单独改变插补方法不得改变观测校正。
    corrected = {}
    for model, steps in result["pipelines"].items():
        method = steps["normalize"]
        if method in by_method:
            a = pd.read_csv(base / by_method[method] / "normalized.csv", index_col=0)
            b = pd.read_csv(root / model / "normalized.csv", index_col=0)
            pd.testing.assert_frame_equal(a, b, check_names=False, atol=1e-8, rtol=0)
        key = method, steps["correct"]
        source = corrected.setdefault(key, model)
        if source != model:
            if (root / model / "corrected.csv").read_bytes() != (root / source / "corrected.csv").read_bytes():
                raise ValueError(f"{model} 与 {source} 插补前的观测校正不一致")
            for case in pd.read_csv(sim / "masks/design.csv").case:
                path = ("pacs/fit/primary/technical_offsets.csv" if steps["correct"] == "joint-normalization"
                        else "omicsGMF/technical_offsets.csv")
                if (sim / case / model / path).read_bytes() != (sim / case / source / path).read_bytes():
                    raise ValueError(f"{case} 只改变插补时出现技术偏移差异")
    for model, steps in norm["pipelines"].items():
        method = steps["normalize"]
        if method in held.index:
            scores.loc[model + "/normalized", "heldout_qc_cv_pct"] = held.loc[method, "heldout_qc_cv_pct"]
    scores.to_csv(folder / "normalization.csv")
    blocks += ["<h3>归一化与外层留板验证 CV %</h3>",
               table(scores[["median_qc_cv_pct", "median_study_cv_pct", "heldout_qc_cv_pct"]]),
               "<h3>完整流程 CV、PCA 方差与填补率均为百分数</h3>", stage_summary(root, result, folder)]
    models = list(result["pipelines"])
    for stage in ("corrected", "imputed"):
        blocks.append("<details open><summary>" + ("校正" if stage == "corrected" else "插补") + "阶段 PCA</summary>")
        for group in (["plate", "biological_group"] if cfg["data"]["has_biogrp"] else ["plate"]):
            blocks.append(pca_plot(root, result, stage, group, models))
        blocks.append("</details>")
    errors = pd.read_csv(sim / "errors.csv")
    widths = pd.read_csv(sim / "asw.csv")
    masks = pd.read_csv(sim / "masks/design.csv")
    if set(errors.case) != set(masks.case):
        raise ValueError("模拟尚未完成所有预设掩码")
    for key, frame in (("errors", errors), ("asw", widths), ("masks", masks)):
        frame.to_csv(folder / (key + ".csv"), index=False)
    blocks.append(f"<h3>模拟插补 {len(masks)} 个掩码</h3>")
    for label, frame, key in [("共同预测 MAE ↓", errors.loc[errors.mechanism.eq("ALL")], "mae_common"),
                              ("预测覆盖率", errors.loc[errors.mechanism.eq("ALL")], "coverage"),
                              ("生物组 ASW", widths, "asw"), ("Plate ASW", widths, "plate_asw")]:
        if frame[key].notna().any():
            values = frame.pivot_table(index="mnar_weight", columns="model", values=key).reindex(columns=models)
            values.to_csv(folder / (key + ".csv"))
            blocks += [f"<h4>{label}</h4>", table(values)]
    blocks.append(f"<small>归一化 {base.name} 常规 {root.name} 模拟 {sim.name}</small>")
    return "".join(blocks)


def generate(triples, dest):
    """合并多数据集，输出可离线阅读的 HTML 和 CSV 压缩包。

    Args:
        triples: 每个数据集的归一化、完整拟合与模拟结果目录。
        dest: 报告输出目录。
    """
    tables = Path(dest) / "tables"
    sections = [dataset(a, b, c, tables) for a, b, c in triples]
    header = """<!doctype html><meta charset=utf-8><title>PACS 研究版比较</title>
    <style>body{font:16px/1.65 system-ui;color:#193749;max-width:1320px;margin:3% auto;padding:1em}
    h2{border-top:3px solid #087568;padding-top:1em}table{border-collapse:collapse;width:100%}
    th,td{padding:.32em .7em;text-align:right;border-bottom:1px solid #d4e6e4}
    th{background:#edf6f5}img{width:100%}summary{cursor:pointer;color:#087568;margin:1em 0}
    .warning{color:#9a400e}small{color:#536575}</style><h1>PACS 研究版对照实验</h1>
    <p>Soft 限幅，Weighted 按残差加权，Adaptive 在训练 QC 内选特征并在联合阶段调整约束。
    Conditional 在 Adaptive 上增加检出概率修正。PACS 为旧版研究流程。omicsGMF 使用中位数归一化。</p>
    <p>归一化留板验证固定预处理肽段集。传统方法不拟合 QC 响应。常规 QC 参与训练，CV 仅统计原始观测。
    PCA 包含 QC。ASW 仅用各流程共同完整的 Study 蛋白及前两主成分，板号负值需结合 PCA 解释。
    遮蔽参数从纯 MCAR 到纯 MNAR。MAE 按共同预测位置还原至原始 log₂ 尺度。各参数只有一轮时不能判断稳定性。
    破折号表示不适用或无有效值。差异蛋白数不代表正确率。</p>"""
    (dest / "research.html").write_text(header + "".join(sections), encoding="utf8")
    with zipfile.ZipFile(dest / "tables.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for _, run, _ in triples:
            for file in (tables / run.parent.name).glob("*.csv"):
                archive.write(file, file.relative_to(tables))
