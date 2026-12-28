"""只读插补模拟结果，用已保存的统计量生成比较表和图。"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from visualization.imputation import plot


def generate(source, dest=None):
    """从独立插补实验目录生成可直接引用的表格和图。

    Args:
        source: 含 errors_summary.csv 和 asw_summary.csv 的实验目录。
        dest: 报告目录，默认按数据集与运行编号保存。
    """
    source = Path(source).resolve()
    dataset = source.parents[1].name
    dest = Path(dest) if dest else Path(os.getenv("PACS_REPORT") or Path(__file__).resolve().parents[1] / "report") / dataset / "imputation" / source.name
    spec = json.loads((source / "simulation.json").read_text(encoding="utf8"))
    errors = pd.read_csv(source / "errors_summary.csv")
    widths = pd.read_csv(source / "asw_summary.csv")
    table = errors.loc[errors.mechanism.eq("ALL")].merge(
        widths, on=["model", "mnar_weight"], validate="one_to_one")
    tables, figures = dest / "tables", dest / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / "comparison.csv", index=False)
    errors.loc[errors.mechanism.ne("ALL")].to_csv(tables / "mechanisms.csv", index=False)
    label = f"{dataset.upper()}   /   Imputation"
    if "protein_limit" in spec:
        label += f"   /   Pilot, first {spec['protein_limit']} proteins"
    plot(table, label, figures / "comparison.png")
    notes = [f"# {label}", "", "![插补对比](figures/comparison.png)", "",
             "[总体指标](tables/comparison.csv) [分机制误差和覆盖率](tables/mechanisms.csv)", "",
             "横轴为模拟参数，0 对应纯 MCAR，1 对应纯 MNAR。实际比例见本轮 masks/design.csv。",
             "图中 MAE 仅比较所有方法都能预测的真值位置。覆盖率分母是全部人工遮蔽位置。",
             "各点为已完成重复的均值，至少两次有效重复才显示标准差。ASW 按共同完整蛋白计算。"]
    if "protein_limit" in spec:
        notes.append("本次仅用于检查流程，不能据此判定模型优劣。")
    if table.asw_mean.isna().all():
        notes.append("生物分组未知或不满足 ASW 条件，未展示生物 ASW。")
    (dest / "summary.md").write_text("\n\n".join(notes), encoding="utf8")
    return dest
