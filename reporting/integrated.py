"""联合展示真实观测的校正质量和配对遮蔽实验，不重新拟合模型。"""
import gzip
from html import escape
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from visualization.integrated import embed, simulation_plot, pca_plot, differential_panel

from data.results import analysis_root, load


MODELS = ("PACS", "omicsGMF")
STAGES = {"filtered": "原始", "normalized": "归一化", "corrected": "校正", "imputed": "插补"}


def paired_results(errors, widths, masks):
    """按同一掩码对齐两种方法，计算逐轮差值，再按 MNAR 参数汇总。

    Args:
        errors: 保存的共同预测 MAE、各自 MAE 和覆盖率。
        widths: 同轮的生物分组和板号 ASW。
        masks: 逐轮机制计数、实际遮蔽率和模拟参数。
    """
    keys = ["case", "repeat", "mnar_weight"]
    total = errors.query("mechanism == 'ALL'").copy()
    total = total.merge(widths, on=keys + ["model"], how="left", validate="one_to_one")
    if set(total.model) != set(MODELS) or total.common_proteins.isna().any():
        raise ValueError("需要两种算法完整的配对结果和 ASW 记录")
    detail = masks[keys + ["mcar_count", "mnar_count", "actual_rate"]].copy()
    detail["mnar_fraction"] = detail.mnar_count / (detail.mcar_count + detail.mnar_count)
    for model in MODELS:
        data = total.loc[total.model.eq(model)]
        if set(data.case) != set(masks.case):
            raise ValueError(f"{model} 尚未完成全部轮次")
        cols = ["mae_common", "mae", "coverage", "plate_asw", "asw", "common_n", "common_proteins"]
        subset = data.set_index(keys)[cols].add_prefix(model + "_")
        detail = detail.join(subset, on=keys, validate="one_to_one")
        for mechanism in ("MCAR", "MNAR"):
            part = errors.loc[errors.model.eq(model) & errors.mechanism.eq(mechanism)]
            detail = detail.join(part.set_index(keys).mae_common.rename(f"{model}_{mechanism}"),
                                 on=keys, validate="one_to_one")
    for col in ("common_n", "common_proteins"):
        if not detail[f"PACS_{col}"].equals(detail[f"omicsGMF_{col}"]):
            raise ValueError("算法的共同预测位置或共同完整蛋白数不匹配")
    if detail[["PACS_mae_common", "omicsGMF_mae_common"]].isna().any().any():
        raise ValueError("存在无法计算共同 MAE 的轮次")
    for col in ("mae_common", "asw", "plate_asw", "MCAR", "MNAR"):
        detail["delta_" + col] = detail["PACS_" + col] - detail["omicsGMF_" + col]
    detail["pacs_lower_mae"] = detail.delta_mae_common < 0
    stats = detail.groupby("mnar_weight")
    means = stats.mean(numeric_only=True).drop(columns=["repeat", "pacs_lower_mae"])
    means["rounds"] = stats.size()
    means["wins"] = stats.pacs_lower_mae.sum()
    for col in ("mae_common", "asw", "plate_asw"):
        for prefix in (*MODELS, "delta"):
            key = f"{prefix}_{col}"
            means[key + "_sd"] = stats[key].std()
    return detail, means


def table_html(rows, columns):
    """按指定顺序显示数值表，缺失指标留为横线。

    Args:
        rows: 每行已按展示精度格式化的单元格。
        columns: 中文列名。
    """
    frame = pd.DataFrame(rows, columns=columns)
    return '<div class="scroll">' + frame.to_html(index=False, border=0, na_rep="—") + "</div>"


def metric_cell(row, model, key):
    """汇总重复遮蔽的均值和样本标准差。

    Args:
        row: 本档参数的汇总行。
        model: 方法名。
        key: 指标名。
    """
    value = row[model + "_" + key]
    sd = row[model + "_" + key + "_sd"]
    if pd.isna(value):
        return "—"
    return f"{value:.4f}" + (f" ± {sd:.4f}" if pd.notna(sd) else "")


def simulation_section(stats, has_group):
    """解释共同预测误差、重复差值和 ASW 的适用范围。

    Args:
        stats: 以 MNAR 参数为索引的配对指标。
        has_group: 是否有独立的生物分组声明。
    """
    comparison, separate, support = [], [], []
    for weight, row in stats.iterrows():
        label = {0: "0 MCAR", 1: "1 MNAR"}.get(weight, f"{weight:g}")
        comparison.append([label, *[metric_cell(row, model, "mae_common") for model in MODELS],
                           f"{row.delta_mae_common:+.4f}", f"{int(row.wins)}/{int(row['rounds'])}"])
        for model in MODELS:
            separate.append([label, model, row[model + "_MCAR"], row[model + "_MNAR"],
                             metric_cell(row, model, "asw"), metric_cell(row, model, "plate_asw")])
        support.append([label, f"{row.actual_rate:.2%}", f"{row.mnar_fraction:.2%}",
                        *[f"{row[m + '_coverage']:.2%}" for m in MODELS],
                        f"{row.PACS_common_n:,.0f}", f"{row.PACS_common_proteins:,.0f}"])
    for r in separate:
        for i in [2, 3]:
            r[i] = "—" if pd.isna(r[i]) else f"{r[i]:.4f}"
    paired = table_html(comparison, ["MNAR 参数", "PACS MAE", "omicsGMF MAE", "差值 P − O", "PACS 误差较低轮数"])
    mechanism = table_html(separate, ["MNAR 参数", "模型", "MCAR MAE", "MNAR MAE", "生物组 ASW", "Plate ASW"])
    coverage = table_html(support, ["MNAR 参数", "实际遮蔽率", "遮蔽中 MNAR 占比", "PACS 覆盖率", "omicsGMF 覆盖率",
                                    "共同预测位置", "ASW 蛋白数"])
    weaker = stats.index[stats.delta_mae_common > 0]
    stronger = stats.index[stats.delta_mae_common < 0]
    text = f"按各档平均 MAE，PACS 在 {len(stronger)} 档较低、{len(weaker)} 档较高。"
    if len(weaker):
        worst = stats.delta_mae_common.idxmax()
        text += f"差距最大的一档为 MNAR 参数 {worst:g}，PACS 高 {stats.loc[worst, 'delta_mae_common']:.4f} log2。"
    if not has_group:
        text += " 该数据集没有已知生物分组，生物组 ASW 无法计算。"
    return f"""
    <h3>遮蔽实验 共同位置的绝对误差</h3>
    <p class="callout">{text}</p>
    <div class="key"><b>PACS</b><b>omicsGMF</b><span>点为轮次均值，误差线为 ±1 个标准差</span></div>
    {simulation_plot(stats)}
    {paired}
    <p>MAE 越小越好。正差表示 PACS 误差更大。每轮先还原到原始 log2 尺度，只在两者都预测成功的位置计算 MAE，再跨轮等权平均。重复轮数反映对遮蔽位置的敏感性，不能替代独立队列。</p>
    <h3>分机制 MAE 与样本结构</h3>
    {mechanism}
    <p>混合机制中，前两列误差分别只看随机遮蔽和低丰度遮蔽。ASW 在该轮插补后的整个 Study 矩阵上计算，使用两算法共同完整的蛋白、前两个主成分和欧氏距离。生物组 ASW 较高表示分离更清楚。正的 Plate ASW 表示同板聚集，负值表示跨板邻近，不能以越负越好排名。</p>
    <details><summary>遮蔽比例、覆盖率和 ASW 支持范围</summary>{coverage}
    <p>实际遮蔽率以原本有观测的 Study 单元格为分母，覆盖率以本轮人工遮蔽位置为分母。位置数和蛋白数均为重复均值。自然缺失没有已知真值，不参与 MAE。</p></details>"""


def stage_section(root, result, dest):
    """呈现常规运行的 CV、PCA、差异分析及其样本范围。

    Args:
        root: 常规运行根目录。
        result: 结果清单。
        dest: 结果表输出目录。
    """
    metrics = pd.read_csv(analysis_root(root) / "metrics.csv", index_col=0)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))["data"]
    has_group = cfg["has_biogrp"]
    rows = []
    for key in ["filtered", *(f"{model}/{stage}" for stage in list(STAGES)[1:] for model in MODELS)]:
        data = metrics.loc[key]
        pc = result["analyses"][key]["variance_pct"]
        scores = pd.read_csv(analysis_root(root) / "analysis" / key / "pca.csv", dtype=str)
        scores.to_csv(dest / ("pca_" + key.replace("/", "_") + ".csv"), index=False, encoding="utf-8-sig")
        label, stage = key.split("/") if "/" in key else ("Raw", key)
        study_cv = data.median_study_cv_pct
        diff = analysis_root(root) / "analysis" / key / "differential.csv"
        significant = strong = "—"
        if has_group and diff.exists():
            d = pd.read_csv(diff)
            significant = int((d.fdr < .05).sum())
            strong = int(((d.fdr < .05) & d.log2FC.abs().ge(1)).sum())
        rows.append([STAGES[stage], label, f"{data.median_qc_cv_pct:.2f}%",
                     "—" if pd.isna(study_cv) else f"{study_cv:.2f}%",
                     f"{pc[0]:.2f}%", f"{pc[1]:.2f}%", significant, strong])
    columns = ["阶段", "算法", "QC CV", "Study CV", "PC1", "PC2", "FDR < 0.05", "再限 |log2FC| ≥ 1"]
    pd.DataFrame(rows, columns=columns).to_csv(dest / "stages.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(dest / "metrics.csv")
    raw_meta = pd.read_csv(root / "data/metadata.csv", index_col=0)
    counts = raw_meta.loc[raw_meta.role.eq("calibration")].plate.value_counts()
    qc_note = "每板仅 1 个 QC，板效应可能吸收 QC 的个体误差。" if counts.max() == 1 else ""
    note = (f"QC CV 取全部 QC 均可观测蛋白的 CV 中位数。{qc_note}PACS 用 QC 约束技术项，训练 QC 的低 CV 不能单独证明 Study 上的改善。")
    if cfg["repeat"]:
        note += "Study CV 先按同材料同板汇总，再对跨板重复求 CV。CV 始终只用原始观测，因此插补后与校正后相同。"
        materials = pd.concat([
            pd.read_csv(analysis_root(root) / "analysis" / model / "corrected/repeat_cv.csv", index_col=0).add_prefix(model + "_")
            for model in MODELS], axis=1)
        materials["delta_cv_pct"] = materials.PACS_cv_pct - materials.omicsGMF_cv_pct
        materials.to_csv(dest / "study_material_cv.csv", encoding="utf-8-sig")
        note += (f"校正后，两种方法都可计算的 {materials.delta_cv_pct.count()} 种材料中，"
                 f"{materials.delta_cv_pct.lt(0).sum()} 种的 PACS CV 更低。")
    else:
        note += "Study 是单次测量，无法计算材料内重复 CV。"
    content = ["<h3>常规实验 未人工遮蔽</h3>", table_html(rows, columns), f"<p>{note}</p>"]
    for stage in ("corrected", "normalized", "imputed"):
        title = STAGES[stage]
        content.append(f'<details {"open" if stage == "corrected" else ""}><summary>{title}后 PCA'
                       + (" 与差异分析" if has_group else "") + "</summary>")
        content.append(pca_plot(root, result, stage, "plate"))
        content.append("<p>常规 PCA 包含 QC 和 Study。按板号着色，缺失仅在 PCA 内以蛋白均值补齐。"
                       "各面板独立拟合，主成分正负号可翻转，解释方差高低不直接代表校正优劣。</p>")
        if has_group:
            content.append(pca_plot(root, result, stage, "biological_group"))
            content.append("<p>同一投影按生物组与 QC 着色。生物组也进入模型，分离程度属于描述性结果。</p>")
            content.append(differential_panel(root, stage, dest))
            content.append("<p>按材料合并重复进样，取 log2 均值后执行双侧 Welch 检验，BH 校正。"
                           "着色条件为 FDR &lt; 0.05 且 |log2FC| ≥ 1。显著数量没有真值，不能用来排名。"
                           "插补后的检验未传播插补不确定性，仅作探索。</p>")
        content.append("</details>")
    if not has_group:
        content.append("<p>无真实生物组，不以样本名构造分组，不做组间差异检验。</p>")
    return "".join(content)



def bias_section(bias):
    """列出纯机制下的偏差，并展示各机制的逐轮均值。

    Args:
        bias: 由原生预测独立复核得到的分机制逐轮误差。
    """
    summary = bias.groupby(["mnar_weight", "mechanism", "model"])[
        ["mean_error", "median_error", "overestimate_fraction"]].mean()
    rows = [[f"{weight:g}", label, model, f"{r.mean_error:+.4f}", f"{r.median_error:+.4f}",
             f"{r.overestimate_fraction:.1%}"] for (weight, label, model), r in summary.iterrows()]
    return (f"<details><summary>误差方向 高估还是低估</summary>"
            + table_html(rows, ["MNAR 参数", "位置类型", "算法", "平均误差", "中位误差", "高估比例"])
            + "<p>误差为预测减真值，正值表示偏高。先按轮计算，再取各轮均值。"
              "低丰度真值被有意选中时，明显正偏是可能的，不能直接外推至自然缺失。</p></details>")


def dataset_report(run, simulation, dest):
    """核对数据来源并生成单数据集报告内容与原始数值表。

    Args:
        run: 未遮蔽的常规实验目录。
        simulation: 同数据同配置的插补模拟目录。
        dest: 汇总表根目录。
    """
    from verification.imputation import check as check_simulation
    from verification.results import check as check_standard

    result, root = load(run)
    dataset = result["dataset"]
    output = dest / dataset
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((simulation / "config.json").read_text(encoding="utf8"))
    baseline = json.loads((root / "config.json").read_text(encoding="utf8"))
    for key in ("rank", "seed", "pipelines", "helps", "min_study", "precursors", "filter"):
        if cfg["options"].get(key) != baseline["options"].get(key):
            raise ValueError(f"{dataset} 两次运行的 {key} 不一致")
    if cfg["data"] != baseline["data"]:
        raise ValueError(f"{dataset} 实验声明不一致")
    for filename in ("metadata.csv", "protein.csv", "help.csv", "features.csv"):
        a, b = root / "data" / filename, simulation / "data" / filename
        if a.exists() != b.exists() or (a.exists() and a.read_bytes() != b.read_bytes()):
            raise ValueError(f"{dataset} 两次运行的 {filename} 不一致")
    spec = json.loads((simulation / "simulation.json").read_text(encoding="utf8"))
    if "protein_limit" in spec:
        raise ValueError("限蛋白试跑结果不能与全蛋白常规实验混用")
    masks = pd.read_csv(simulation / "masks/design.csv")
    errors = pd.read_csv(simulation / "errors.csv")
    widths = pd.read_csv(simulation / "asw.csv")
    detail, stats = paired_results(errors, widths, masks)
    check_standard(root)
    bias = check_simulation(simulation)
    for table, name in [(detail, "paired_cases"), (stats.reset_index(), "paired_summary"),
                        (errors, "errors"), (widths, "asw"), (bias, "bias"), (masks, "masks")]:
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    has_group = cfg["data"]["has_biogrp"]
    meta = pd.read_csv(root / "data/metadata.csv", index_col=0)
    study = meta.loc[meta.role.eq("study")]
    label = escape(dataset.upper())
    count = result["metrics"]["filtered"]["proteins"]
    summary = stats.delta_mae_common
    cards = (f'<a href="#{label}"><strong>{label}</strong> {count:,} 个蛋白'
             f'<br>共同 MAE 较低的档数 &nbsp; PACS {int((summary < 0).sum())} / {len(stats)}</a>')
    cv = result["metrics"]
    overview = []
    for model in MODELS:
        corrected = cv[model + "/corrected"]
        study_value = corrected.get("median_study_cv_pct")
        bio = stats[model + "_asw"].mean()
        overview.append([model, f"{stats[model + '_mae_common'].mean():.4f}",
                         f"{stats[model + '_coverage'].mean():.2%}",
                         "—" if pd.isna(bio) else f"{bio:.4f}", f"{stats[model + '_plate_asw'].mean():.4f}",
                         f"{corrected['median_qc_cv_pct']:.2f}%",
                         "—" if pd.isna(study_value) else f"{study_value:.2f}%"])
    summary_table = table_html(overview, ["算法", "共同 MAE", "覆盖率", "生物组 ASW", "Plate ASW", "QC CV", "Study CV"])
    body = f"""
    <section id="{label}"><header><h2>{label}</h2>
    <div>{len(study)} 次 Study {study.material_id.nunique()} 种材料 {meta.role.eq("calibration").sum()} 次 QC {meta.plate.nunique()} 块板</div></header>
    <p>模拟用 {len(masks)} 份配对掩码，每档 {spec["repeats"]} 次。目标遮蔽率 {spec["mistot"]:.1%}，实际范围 {masks.actual_rate.min():.2%} – {masks.actual_rate.max():.2%}。
    模拟种子 {spec["seed"]}，模型种子 {cfg["options"]["seed"]}，低秩维数 {cfg["options"]["rank"]}。</p>
    {summary_table}
    <p>上表前四项对不同模拟档位等权平均；最后两项为无人工遮蔽时校正阶段的中位 CV。不同档位在真实实验中的发生比例未知，选择算法时请对照下方分档结果。</p>
    {simulation_section(stats, has_group)}
    {bias_section(bias)}
    {stage_section(root, result, output)}
    <footer>常规运行 {escape(result['run'])} 模拟运行 {escape(simulation.name)} 已核对输入、掩码、技术偏移、MAE、覆盖率和 ASW</footer>
    </section>"""
    return cards, body


def mask_overlap(simulation):
    """计算同一参数不同轮次的遮蔽位置重合度，包含两种机制。

    Args:
        simulation: 已完成校验的插补实验目录。
    """
    folder = Path(simulation) / "masks"
    rows = []
    for weight, masks in pd.read_csv(folder / "design.csv").groupby("mnar_weight"):
        held = []
        for name in masks.case:
            with gzip.open(folder / f"{name}.bin.gz", "rb") as stream:
                held.append(np.frombuffer(stream.read(), dtype=np.uint8) != 0)
        ratios = []
        for i, a in enumerate(held):
            for b in held[:i]:
                union = (a | b).sum()
                if union:
                    ratios.append((a & b).sum() / union)
        rows.append(dict(mnar_weight=weight, mean_jaccard=np.mean(ratios) if ratios else np.nan,
                         pairs=len(ratios), distinct_cells=np.logical_or.reduce(held).sum(),
                         always_held=np.logical_and.reduce(held).sum()))
    return pd.DataFrame(rows)


def generate(pairs, dest):
    """生成可离线打开的配对比较报告和 CSV 汇总包。

    Args:
        pairs: 每个数据集的一对常规运行、插补运行目录。
        dest: 本次报告保存目录。
    """
    dest = Path(dest)
    tables = dest / "tables"
    cards, body, simulations = [], [], {}
    for run, sim in pairs:
        card, section = dataset_report(Path(run), Path(sim), tables)
        simulations[load(run)[0]["dataset"]] = sim
        cards.append(card)
        body.append(section)
    template = Path(__file__).with_name("comparison.html").read_text(encoding="utf8")
    html = template.replace("{{CARDS}}", "".join(cards)).replace("{{SECTIONS}}", "".join(body))
    save_report(dest, simulations, html)


def save_report(dest, simulations, html):
    """把掩码稳定性与合并结果一起保存，打包对应的明细表。

    Args:
        dest: 汇总报告目录。
        simulations: 数据集名称到模拟目录的映射。
        html: 已填入逐数据集结果的 HTML。
    """
    tables = dest / "tables"
    rows = []
    for dataset, simulation in simulations.items():
        overlap = mask_overlap(simulation)
        overlap.to_csv(tables / dataset / "overlap.csv", index=False)
        for row in overlap.itertuples():
            rows.append([dataset.upper(), f"{row.mnar_weight:g}", row.pairs,
                         f"{row.mean_jaccard:.2%}" if row.pairs else "—",
                         f"{row.distinct_cells:,}", f"{row.always_held:,}"])
    overlap_table = table_html(rows, ["数据集", "MNAR 参数", "轮次对数", "平均 Jaccard", "至少一次被遮蔽", "每次都被遮蔽"])
    html = html.replace("{{OVERLAP}}", overlap_table)
    (dest / "comparison.html").write_text(html, encoding="utf8")
    with zipfile.ZipFile(dest / "tables.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key in simulations:
            for file in sorted((tables / key).glob("*.csv")):
                archive.write(file, file.relative_to(tables))
    print(dest / "comparison.html")
