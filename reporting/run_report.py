"""从已发布的图表生成可离线打开的蛋白组分析报告。"""
from html import escape
import json

import pandas as pd

from .components import figure, page, table
from .algorithms import algorithm_summary
from .overview import filter_summary, overview
from .pdf_export import export_pdf


def generate(dest, run, plan):
    """只读实验快照和分析结果，按可用图表组织正文及导航。"""
    dataset = run.parent.name
    snapshot = json.loads((run / "config.json").read_text(encoding="utf8"))
    formats = plan["output"]["formats"]
    stages = pd.read_csv(dest / "stages.csv")
    cv = pd.read_csv(dest / "qc_cv.csv", index_col=0) / 100
    nav = ['<a href="#overview">项目概览</a>']
    parts = []

    def section(key, label):
        """根据实际展示的章节生成锚点和连续编号。"""
        if len(nav) > 1:
            parts.append("</section>")
        nav.append(f'<a href="#{key}">{label}</a>')
        parts.append(f'<section id="{key}"><h2><span>{len(nav)-1:02}</span>{label}</h2>')

    audit_path = run / "data/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf8")) if audit_path.is_file() else {}
    help_screen = run / "data/HELP_screen.csv"
    if audit.get("helps") and help_screen.is_file():
        audit["helps"]["n_input"] = pd.read_csv(help_screen, keep_default_na=False).Peptide.nunique()
    parts.append(overview(run, plan, stages, cv, audit))
    section("filter", "筛选标准与结果")
    parts.append(filter_summary(snapshot, stages, audit))
    if (audit.get("helps") or {}).get("unstable"):
        parts.append('<p class="warning">HELPs 筛选未达到完整性或 QC CV 要求。结果使用最后一组阈值，请谨慎解读。</p>')

    section("algorithms", "算法与评价设计")
    parts.append(algorithm_summary(snapshot, stages, run))
    parts.append("<h3>Study 研究样本</h3><p>用 Study 进样计算缺失率、填补比例和 PCA。"
                 "不同研究材料之间存在生物差异，把它们一起计算 CV 会混入这些差异。</p>")
    repeats = int(stages.iloc[0].repeat_materials)
    if repeats:
        parts.append(f"<p>Filter 中有 {repeats} 份 Study 材料可用于跨板比较。对同一材料先按板平均 log₂ 丰度，"
                     "再对各板均有观测的蛋白计算线性尺度 CV。先取每份材料内的中位数，再取材料间的中位数。</p>")
    else:
        parts.append("<p>本次没有可计算跨板 CV 的重复 Study 材料，因此不报告 Study 重复性。</p>")
    parts.append("<h3>QC 质控进样</h3><p>同一质控材料反复进样时，测量值的波动可用于评估技术重复性。"
                 "校准 QC 参与拟合，CV 降低本身不能证明研究样本的生物差异得到保留。</p>")
    parts.append("<h3>插补评价</h3><p>自然缺失位置没有实测真值，填补比例只能说明填了多少。</p>")
    if plan["imputation_benchmark"]:
        parts.append("<p>在已观测位置人工遮蔽，再将预测还原至原始 log₂ 尺度。误差比较限于两种方法均给出预测的位置。</p>")

    section("stages", "阶段变化")
    colors = {"Raw": "#89939D", "PACS3": "#037F79", "omicsGMF": "#D56942"}
    parts.append('<div class="summary">')
    base = cv.Raw.median()
    for method in cv:
        value = cv[method].median()
        label = "Filter" if method == "Raw" else method
        stage = "筛选后基线" if method == "Raw" else "校正后" if f"{method}/corrected" in stages.stage.values else "归一化后"
        delta = f" 较 Filter {value/base-1:+.1%}" if method != "Raw" and base > 0 else ""
        parts.append(f'<div class="stat" style="--dot:{colors.get(method, "#526676")}"><b>{label}</b><strong>{value:.4f}</strong>'
                     f'<small>{stage} QC CV 中位数{delta}</small></div>')
    parts.append("</div>")
    if (dest / "stage_cv.csv").exists():
        parts.append(figure(dest, formats, "stage_cv", "逐阶段 CV 与相对降幅",
               '点为中位数，误差线为第 25 至第 75 百分位。QC 按蛋白统计。仅有跨板重复材料时展示 Study CV。'
               '降幅为负表示 CV 上升，末行与 Filter 比较。新增插补值不参与 CV 计算。<a href="stage_cv.csv">逐阶段数据</a>'))
    cols = ["stage", "proteins", "runs", "median_qc_cv_pct", "median_study_cv_pct", "study_missing_pct"]
    stage_table = stages[cols].copy()
    stage_table[cols[3:5]] /= 100
    if not stages.median_study_cv_pct.notna().any():
        stage_table = stage_table.drop(columns="median_study_cv_pct")
    parts.append(table(stage_table, "stages.csv", "阶段指标明细（CV 为比例，CSV 中为百分数）"))

    if (dest / "normalization_cv_summary.csv").exists() or (dest / "normalization_density.csv").exists():
        section("normalization", "归一化")
        if (dest / "normalization_cv_summary.csv").exists():
            parts.append(figure(dest, formats, "normalization_cv", "仅归一化后的 QC CV 比较",
                   '仅比较所有归一化方案下每次 QC 进样都有数值的蛋白，每个点代表一个蛋白，箱体为四分位区间。center-median 对应 omicsGMF 前处理，'
                   'HELPs 对应 PACS3 初始归一化。其他传统方法从 Filter 独立计算，均未加入板校正或插补。'
                   '<a href="normalization_cv.csv">逐蛋白 CV</a>'))
            parts.append(table(pd.read_csv(dest / "normalization_cv_summary.csv"), "normalization_cv_summary.csv",
                  "归一化指标（中位数相对 Filter 的差值）", True))
        if (dest / "normalization_density.csv").exists():
            parts.append(figure(dest, formats, "normalization_density", "归一化前后的蛋白丰度分布",
                   '每条曲线对应一次进样，颜色表示板号。各面板的 log₂ 丰度分箱和密度刻度相同，排除缺失值。'
                   '<a href="normalization_density.csv">密度数据</a>'))

    section("qc", "QC 重复性")
    parts.append(f"<p>Filter 保留的 {int(stages.iloc[0].proteins):,} 个蛋白组中，有 {len(cv):,} 个在 Filter 和各方法"
                 "插补前的比较矩阵中，每次 QC 进样都有测量值。下图只比较这批蛋白，其他蛋白仍保留在 Study 分析矩阵中。</p>")
    parts.append(figure(dest, formats, "qc_cv", "QC 进样间的蛋白变异系数",
                        "每个点代表一个蛋白。CV 为线性强度的样本标准差除以均值，0.1 对应 10%。"))
    summary = cv.describe().T.rename_axis("method").reset_index()
    parts.append(table(summary[["method","count","25%","50%","75%"]], "qc_cv.csv", "QC 分布明细（CSV 中为百分数）"))

    section("pca", "样本结构")
    parts.append(figure(dest, formats, "pca_plate", "按板号着色",
           'PCA 仅使用 Study 进样。选取 Filter 和各方法插补前的比较矩阵中每次 Study 进样都有数值的蛋白，分别计算主成分。坐标轴标注解释方差比例。<a href="pca.csv">主成分得分</a>'))
    if snapshot["data"].get("has_biogrp", True):
        parts.append(figure(dest, formats, "pca_biological_group", "按生物分组着色", "比较各组样本在主成分空间中的分布及重叠程度。"))


    volcano_index = dest / "volcano_summary.csv"
    if snapshot["data"].get("has_biogrp", True) and volcano_index.is_file():
        contrasts = pd.read_csv(volcano_index, keep_default_na=False)
        if not contrasts.empty:
            section("volcano", "组间差异与火山图")
            parts.append('<p>仅分析 Study 插补前的观测值。先对同一材料的 log₂ 丰度取均值，再按生物组两两进行 Welch 检验。'
                         '每组每个蛋白至少有两份独立材料，且至少一组方差大于零。每个方法和组对内分别做 BH 校正。'
                         '横轴为比较组减参照组的 log₂ 丰度均值差，纵轴为 −log₁₀ FDR。'
                         '红色表示上调，蓝色表示下调，均要求 FDR &lt; 0.05 且 |log₂FC| ≥ 1。'
                         '结果用于探索，未单独建模板效应。<a href="differential.csv" download>下载逐蛋白检验结果</a></p>')
            for contrast, group in contrasts.groupby("contrast"):
                first = group.iloc[0]
                label = f"{escape(str(first.comparison))} 对比 {escape(str(first.reference))}"
                counts = "；".join(f"{escape(row.method)} 检验 {row.tested:,} 个，上调 {row.up:,} 个，下调 {row.down:,} 个"
                                  for row in group.itertuples())
                parts.append(figure(dest, formats, f"volcano_{contrast:02d}", label, counts + "。"))
            parts.append('<a class="download" download href="volcano_summary.csv">下载各组对差异蛋白计数</a>')

    if plan["imputation_benchmark"]:
        section("imputation", "模拟插补")
        scores = pd.read_csv(dest / "imputation.csv")
        overall = scores.loc[scores.mechanism == "ALL"].copy()
        parts.append(f'<small>模拟编号 {escape(plan["simulation_id"])} 共 {overall.case.nunique()} 轮遮蔽</small>')
        spec = run.parent / "imputation" / plan["simulation_id"] / "simulation.json"
        rate = json.loads(spec.read_text(encoding="utf8"))["mistot"]
        parts.append(f"<p>各轮固定的目标遮蔽比例为 <b>{rate:.2%}</b>，仅对筛选后 Study 的已观测位置新增缺失。"
                     "自然缺失和 QC 不参与遮蔽。实际比例会随 MNAR 权重及随机抽样波动。</p>")
        if "coverage" not in overall:
            raise ValueError("缺少各方法独立覆盖率，请先执行 --only metrics 更新 imputation.csv")
        overall[["coverage", "common_coverage"]] *= 100
        metrics = ["mae", "rmse", "pearson", "coverage", "common_coverage"]
        means = overall.groupby("method")[metrics].mean().reset_index()
        parts.append("<p>单独覆盖率为该方法成功预测数除以人工遮蔽数。共同覆盖率只计所有方法均成功预测的位置。"
                     "MAE、RMSE 和 Pearson r 均使用这些共同位置，按轮等权汇总。</p>")
        parts.append(table(means, "imputation.csv", "模拟插补误差与覆盖率（逐轮均值）", True))
        parts.append(figure(dest, formats, "imputation", "插补值与真实值",
               '仅比较双方均能预测的人工缺失位，加回技术偏移后在原始 log₂ 尺度计算误差。'
               '每轮最多展示 400 对位置，标注值取全量逐轮指标的均值，误差线为重复间标准差。'
               '<a href="scatter.csv">散点数据</a>'))
        by_weight = overall.groupby(["mnar_weight", "method"])
        parts.append(table(by_weight[metrics].mean().reset_index(),
              "imputation.csv", "按 MNAR 权重汇总（每轮等权）", True))
        counts = by_weight[["masked", "predicted", "common_n"]].sum().reset_index()
        parts.append(table(counts, "imputation.csv", "各权重的遮蔽与成功预测数（逐轮累加）", True))
        if (dest / "imputation_ranks.csv").exists():
            selected = pd.read_csv(dest / "imputation_ranks.csv")
            if "failure" in selected and selected.failure.notna().any():
                count = selected.failure.notna().sum()
                parts.append(f'<p class="warning">有 {count} 轮的 PACS3 部分候选秩未收敛。每轮均已选出收敛模型并计入比较。</p>')
            parts.append('<p>每轮先遮蔽，再分别重新选秩并拟合。<a href="imputation_ranks.csv" download>下载逐轮选秩记录</a></p>')

    if (dest / "tests.csv").exists():
        section("tests", "配对检验")
        parts.append("<p>QC CV 按板整体交换，MAE 在相同 MNAR 权重内按掩码配对。双侧置换检验在本数据集内统一做 BH 校正。"
                     "改善值为参照减去当前方法，QC CV 的差值以百分点计。星号对应 q 小于 0.05、0.01、0.001，ns 表示未达显著性。</p>")
        tests = pd.read_csv(dest / "tests.csv")
        parts.append(table(tests.filter(items=["metric","mnar_weight","method","reference","unit","n","improvement","p","q","stars"]),
              "tests.csv", "配对统计与校正结果", True))

    section("settings", "实验设置")
    options = snapshot["options"]
    settings = [("实验编号", run.name), ("蛋白矩阵", snapshot["data"].get("protein")),
                ("元数据", snapshot["data"].get("metadata")), ("随机种子", options.get("seed")),
                ("模型秩", options.get("rank")), ("HELPs 筛选方案", options.get("helps"))]
    parts.append("<table>" + "".join(f"<tr><td>{label}</td><td>{escape(str(value))}</td></tr>"
                                     for label, value in settings if value is not None) + "</table>")
    if (dest / "rank_selection.csv").is_file():
        parts.append('<a href="rank_selection.csv" download>下载常规实验选秩记录</a>')
    parts.append("<details><summary>原始实验配置</summary><pre>" +
                 escape(json.dumps(snapshot["options"], ensure_ascii=False, indent=2)) + "</pre></details></section>")
    html = page(dest, dataset, nav, parts)
    path = dest / "index.html"
    path.write_text(html, encoding="utf8")
    if plan["output"].get("report_pdf"):
        export_pdf(path)
