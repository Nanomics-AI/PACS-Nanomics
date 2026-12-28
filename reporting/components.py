"""组装离线报告的导航、表格、图件和页面框架。"""
from html import escape
from pathlib import Path
from urllib.parse import quote


def dataset_links(dest, name):
    """只链接同编号、同方法、同模拟设计的已发布报告。"""
    if len(dest.parents) < 3 or dest.parents[1].name != name:
        return ""
    links = []
    for sibling in sorted(dest.parents[2].iterdir()):
        target = sibling / dest.parent.name / dest.name / "index.html"
        if sibling.name != name and not target.is_file():
            continue
        href = quote("../../../" + target.relative_to(dest.parents[2]).as_posix())
        current = ' aria-current="page"' if sibling.name == name else ""
        links.append(f'<a href="{href}"{current}>{escape(sibling.name.upper())}</a>')
    return "".join(links) if len(links) > 1 else ""


def table(frame, file, title, opened=False):
    """表头使用中文，下载保留原始字段、单位与精度。"""
    labels = {"method": "方法", "stage": "阶段", "proteins": "蛋白数", "runs": "进样数",
              "median_qc_cv_pct": "QC CV 中位数", "median_study_cv_pct": "重复材料 CV",
              "study_missing_pct": "Study 缺失率 (%)", "count": "蛋白数", "q25": "P25",
              "q75": "P75", "median_cv": "CV 中位数", "change_vs_raw": "与 Filter 的差值",
              "mnar_weight": "MNAR 权重", "common_n": "共同预测数", "masked": "遮蔽数",
              "mae": "MAE", "rmse": "RMSE", "pearson": "Pearson r", "rank": "秩",
              "criterion": "内部准则", "score": "验证误差", "selected": "入选", "failure": "候选未收敛原因",
              "case": "掩码", "repeat": "重复", "coverage": "单独覆盖率 (%)",
              "common_coverage": "共同覆盖率 (%)", "predicted": "单独预测数",
              "metric": "指标", "reference": "参照", "unit": "配对单位", "improvement": "改善值",
              "stars": "显著性", "50%": "中位数", "25%": "P25", "75%": "P75"}
    parts = []
    # 保留历史 CSV 的字段与取值，仅统一报告中的筛选后基线名称。
    frame = frame.replace({"Raw": "Filter", "filtered": "Filter"}).rename(columns=labels)
    state = " open" if opened else ""
    parts.append(f'<details class="data"{state}><summary>{title}</summary><div class="table-wrap">')
    parts.append(frame.to_html(index=False, border=0, na_rep="—", float_format=lambda v: f"{v:.5g}"))
    parts.append(f'</div><a class="download" download href="{file}">下载 CSV {file}</a></details>')
    return "".join(parts)


def figure(dest, formats, stem, label, description):
    """按实际存在的图件提供离线预览和原始格式下载。"""
    parts = []
    files = [f"{stem}.{fmt}" for fmt in formats if (dest / f"{stem}.{fmt}").is_file()]
    if not files:
        return f"<p>{description}</p>"
    preview = next((f for f in files if f.endswith((".png", ".svg"))), None)
    parts.append(f'<article><div class="figure-head"><h3>{label}</h3><div class="tools">')
    if preview:
        parts.append('<button type="button">放大查看</button>')
    for file in files:
        fmt = file.split(".")[-1].upper()
        parts.append(f'<a href="{file}" download title="下载 {file}">↓ {fmt}</a>')
    parts.append("</div></div>")
    if preview:
        parts.append(f'<button class="preview" aria-label="放大{label}"><img src="{preview}" alt="{label}"></button>')
    parts.append(f"<p>{description}</p></article>")
    return "".join(parts)


def page(dest, dataset, nav, parts):
    """将样式和脚本内嵌到页面，离线打开时无需额外资源。"""
    name = escape(dataset)
    css = Path(__file__).with_name("paper.css").read_text(encoding="utf8")
    script = Path(__file__).with_name("paper.js").read_text(encoding="utf8")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} PACS 蛋白组分析</title><style>{css}</style></head>
<body><header><div class="wrap"><div class="tools"><b>PACS</b><span>蛋白组分析报告</span></div>
<div class="tools"><div class="dataset">{dataset_links(dest, dataset)}</div>
<button id="print">打印报告</button></div></div></header>
<nav aria-label="报告目录"><div>{''.join(nav)}</div></nav><main>{''.join(parts)}</main>
<dialog aria-labelledby="viewer-title"><div class="figure-head"><h3 id="viewer-title"></h3>
<div class="tools"><button data-less aria-label="缩小">−</button><output>100%</output>
<button data-more aria-label="放大">＋</button><button data-fit>适应窗口</button>
<button class="close" autofocus>关闭</button></div></div><div class="canvas"><img alt=""></div></dialog>
<script>{script}</script></body></html>"""
