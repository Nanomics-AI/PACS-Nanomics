"""使用已有阶段表格生成常规报告。"""
from pathlib import Path
import shutil

import pandas as pd

from data.results import analysis_root, load
from visualization.summary import plot_quality, plot_pca, plot_diff


def generate(source, dest):
    """只读取结果，保留每个阶段的统计表、图和跳过原因。

    Args:
        source: 结果清单或输出目录。
        dest: 本次报告目标目录。
    """
    result, root = load(source)
    tables, figures = Path(dest) / "tables", Path(dest) / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame.from_dict(result["metrics"], orient="index")
    table.to_csv(tables / "summary.csv", index_label="stage")
    title = result["dataset"].upper() + "  /  " + result["run"]
    plot_quality(table, title, figures / "summary.png")
    notes = [f"# {title}", "", "![阶段指标](figures/summary.png)", "",
             "[阶段指标表](tables/summary.csv)", ""]
    for name, status in result.get("pacs", {}).items():
        notes.append(f"- {name} 科研发布状态为 {status.get('scientific_release_status', '未知')}")
    for name, info in result.get("native", {}).items():
        if "fixed" in info:
            pd.DataFrame([info["fixed"]]).to_csv(tables / f"{name}_fixed.csv", index=False)
            notes.append(f"- [{name} 固定技术基线](tables/{name}_fixed.csv)")
        if info.get("holdout"):
            pd.DataFrame(info["holdout"]).to_csv(tables / f"{name}_holdout.csv", index=False)
            notes.append(f"- [{name} 遮蔽预测](tables/{name}_holdout.csv)")
    for file in (analysis_root(root) / "data/figures").glob("*.png"):
        shutil.copyfile(file, figures / file.name)
        notes.append(f"- [HELP 诊断](figures/{file.name})")
    for key, details in result.get("analyses", {}).items():
        folder = analysis_root(root) / "analysis" / key
        tag = key.replace("/", "__")
        notes.extend(["", f"## {key}", ""])
        for field in ("repeat_skip", "diff_skip", "pca_skip"):
            if field in details:
                notes.append(f"- {details[field]}")
        for filename in details.get("figures", []):
            target = figures / f"{tag}_qa_{filename}"
            shutil.copyfile(folder / filename, target)
            notes.append(f"- [{Path(filename).stem}](figures/{target.name})")
        if key.endswith("/imputed"):
            notes.append("- 差异检验仅供探索，未计入插补不确定性。CV 仅统计原始观测。")
        if details["variance_pct"]:
            plot_pca(pd.read_csv(folder / "pca.csv"), details["variance_pct"],
                     figures / f"{tag}_pca.png")
            notes.append(f"- [PCA](figures/{tag}_pca.png)")
        if "diff_skip" not in details:
            plot_diff(pd.read_csv(folder / "differential.csv"), figures / f"{tag}_diff.png")
            notes.append(f"- [差异分析](figures/{tag}_diff.png)")
        for name in ("repeat_cv", "differential"):
            if (folder / f"{name}.csv").exists():
                shutil.copyfile(folder / f"{name}.csv", tables / f"{tag}_{name}.csv")
                notes.append(f"- [{name}](tables/{tag}_{name}.csv)")
    (Path(dest) / "summary.md").write_text("\n".join(notes), encoding="utf8")
