"""从实验快照和已发布表格整理项目概览与算法说明。"""
from html import escape

import pandas as pd


def overview(run, plan, stages, cv, audit):
    """按各阶段实际的 Study 进样和蛋白集合计算缺失率。"""
    raw = stages.iloc[0]
    meta = pd.read_csv(run / "data/metadata.csv", index_col=0)
    study = meta.role.eq("study")
    rows = [
        ("数据集", run.parent.name.upper()),
        ("实验编号", run.name),
        ("分析方法", " / ".join(m for m in cv if m != "Raw") or "Filter"),
    ]
    screen_path = run / "data/sample_screen.csv"
    if screen_path.is_file():
        screen = pd.read_csv(screen_path)
        before = screen.loc[screen.role.eq("study")]
        rows.append(("筛选前 研究进样 / 校准 QC / 全部进样",
                     f"{len(before):,} / {screen.role.eq('calibration').sum():,} / {len(screen):,}"))
        rows.append(("筛选前 研究样本所在板数", before.plate.nunique()))
        total = len(before) * audit.get("input_proteins", 0)
        if total:
            missing = total - before.detected_proteins.sum()
            rows.append(("筛选前 Study 缺失数（比例）", f"{missing:,}（{missing/total:.2%}）"))
    elif audit.get("sample_filter"):
        rows.append(("筛选前 全部进样", f"{audit['sample_filter']['input_runs']:,}"))
    if "input_proteins" in audit:
        rows.append(("筛选前 蛋白组数", f"{audit['input_proteins']:,}"))
    rows.extend([
        ("Filter 筛选后 研究进样 / 校准 QC / 全部进样",
         f"{study.sum():,} / {meta.role.eq('calibration').sum():,} / {len(meta):,}"),
        ("Filter 筛选后 研究样本所在板数", meta.loc[study, "plate"].nunique()),
        ("Filter 筛选后蛋白组数", f"{int(raw.proteins):,}"),
        ("可评估跨板重复性的 Study 材料数", int(raw.repeat_materials)),
    ])
    helps = audit.get("helps") or {}
    retained = helps.get("n_retained")
    if retained is not None:
        if "n_input" in helps:
            rows.append(("HELPs 输入 / 保留（按肽段去重）", f"{helps['n_input']:,} / {retained:,}"))
        else:
            rows.append(("保留的 HELPs 特征数", retained))
    rows.append(("Filter Study 缺失数（比例）",
                 f"{int(raw.study_missing):,}（{raw.study_missing_pct:.2f}%）"))
    for row in stages[stages.stage.str.endswith("/imputed")].itertuples():
        method = row.stage.split("/")[0]
        fill_rate = f"{row.fill_pct:.2f}%" if pd.notna(row.fill_pct) else "无缺失"
        rows.append((f"{method} 自然缺失填补数（填补率）",
                     f"{int(row.filled):,}（{fill_rate}）"))
        rows.append((f"{method} 剩余缺失数（占 Study 全部位置）",
                     f"{int(row.study_missing):,}（{row.study_missing_pct:.2f}%）"))
    if raw.repeat_materials:
        for row in stages.itertuples():
            if row.stage == "filtered" or row.stage.endswith("/corrected"):
                label = "Filter" if row.stage == "filtered" else row.stage.split("/")[0]
                if pd.notna(row.median_study_cv_pct):
                    rows.append((f"{label} Study 跨板 CV 中位数", f"{row.median_study_cv_pct:.2f}%"))
    for method in cv:
        label = "Filter" if method == "Raw" else method
        rows.append((f"{label} QC CV 中位数", f"{cv[method].median():.2%}"))
    if plan["imputation_benchmark"]:
        rows.append(("模拟插补编号", plan["simulation_id"]))
    body = "".join(f"<tr><td>{escape(label)}</td><td>{escape(str(value))}</td></tr>" for label, value in rows)
    return f"""<div class="overview" id="overview">
    <div class="eyebrow">PACS　 /　 PROTEOMICS</div>
    <h1>蛋白组数据质量与归一化分析报告</h1>
    <p>比较各处理阶段的技术波动、样本结构与缺失情况。校准 QC 参与拟合，不能作为独立验证。插补值为模型估计值。</p>
    <h2>Project overview</h2>
    <table><thead><tr><th>项目</th><th>结果</th></tr></thead><tbody>{body}</tbody></table></div>"""


def filter_summary(snapshot, stages, audit):
    """按运行时审计记录说明各步阈值，区分蛋白筛选与方法专用的内标筛选。"""
    baseline = stages.iloc[0]
    parts = ["<p>Filter 指完成以下筛选、尚未归一化的蛋白矩阵。所有方法使用同一份矩阵。"
             "蛋白强度仅在为有限正数时计作检出，随后取 log₂。</p>"]
    sample = audit.get("sample_filter")
    if sample:
        limit = sample["min_proteins"]
        rule = f"每次 Study 进样至少检出 {limit:,} 个蛋白组" if limit else "未设置单次 Study 进样的最低蛋白检出数"
        parts.append(f"<h3>进样筛选</h3><p>{rule}，保留全部 QC。输入 {sample['input_runs']:,} 次进样，"
                     f"剔除 {sample['dropped_study']:,} 次 Study 进样，保留 {int(baseline.runs):,} 次进样。</p>")
    if "input_proteins" in audit:
        parts.append(f"<h3>蛋白组筛选</h3><p>输入 {audit['input_proteins']:,} 个蛋白组。</p>")
    if audit.get("precursors"):
        precursors = audit["precursors"]
        parts.append(f"<p>前体匹配：排除 SILAC 重标前体，要求前体在至少一次进样中强度大于 0。"
                     f"{precursors['matched']:,} 条匹配记录中保留 {precursors['retained']:,} 条。"
                     f"去掉没有合格前体的 {len(audit['excluded_protein_groups']):,} 个蛋白组。</p>")
    if audit.get("filter"):
        peptide = audit["filter"]
        parts.append(f"<p>肽段筛选：只保留最小唯一蛋白组中检出比例至少为 {peptide['min_observed_fraction']:.1%} 的肽段，"
                     f"去掉没有合格肽段的 {peptide['dropped_proteins']:,} 个蛋白组。</p>")
    elif snapshot["options"].get("filter") is False:
        parts.append("<p>未启用额外的肽段唯一性和检出比例筛选。</p>")
    protein = audit.get("protein_filter")
    if protein:
        rule = f"至少在 {protein['min_study']} 次 Study 进样中检出，QC 不计入次数"
        fraction = protein["min_study_fraction"]
        if fraction:
            scope = "至少一个生物组内" if protein["by_group"] else "全部 Study 进样中"
            rule += f"，且{scope}检出比例至少为 {fraction:.2%}"
        else:
            rule += "，不另设检出比例门槛"
        parts.append(f"<p>Study 检出要求：{rule}。{protein['candidates']:,} 个候选蛋白组中，"
                     f"剔除 {protein['candidates']-protein['retained']:,} 个，保留 <b>{protein['retained']:,}</b> 个。</p>")
    else:
        parts.append(f"<p>实验未保存蛋白检出筛选明细。Filter 包含 {int(baseline.proteins):,} 个蛋白组。</p>")
    helps = audit.get("helps")
    if helps:
        count = f"输入 {helps['n_input']:,} 条" if "n_input" in helps else "输入数量未记录"
        parts.append(f"<h3>HELPs 内标筛选</h3><p>在保留的进样中按肽段去重，{count}，"
                     f"最终保留 {helps['n_retained']:,} 条内标。内标单独筛选，不决定上面的蛋白组去留。</p>")
    if helps and snapshot["options"].get("helps") == "p8_7_complete_all":
        parts.append("<p>"
                     "要求峰检测为 PASS、共同离子对至少 2 个，且所有进样的峰面积均为有限正数。"
                     "先要求至少 8 个扫描点。若完整内标不足 5 条或没有一条的 QC CV ≤ 15%，改用 7 个扫描点。"
                     f"本次使用至少 {helps['min_scan_points']} 个扫描点。"
                     "15% 用于判断是否调整扫描点门槛，不用于逐条剔除内标。</p>")
        if helps.get("trials"):
            final = helps["trials"][-1]
            parts.append(f"<p>最终有 {final['n_complete_HELPs']} 条完整内标，其中 {final['n_QC_CV_pass']} 条的 QC CV ≤ 15%。</p>")
    return "".join(parts)
