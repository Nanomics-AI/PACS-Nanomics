"""按需检查本地真实输入，不参与自动化测试或生产流程。"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from data.dataset import load_info
from data.features import make_feature_from_peptide, make_feature_from_sample
from data.help import processing_helps, help_statistics
from data.prepare import prepare
from metrics.missingness import classify_missingness
from metrics.results_log import log_figure, log_table



def check_dataset():
    """打印注册数据集。"""
    inputs = Path(__file__).parent.parent / "input"
    info = load_info(inputs / "data_info.json", inputs)
    print(json.dumps(info, indent=2, ensure_ascii=False), file=sys.stderr)



def check_features():
    """检查肽段和样本特征。"""
    from data.read_file import read_metadata, read_protein

    root = Path(__file__).parent.parent / "input" / "dyf"
    meta_file = root / "metadata.xlsx"
    pg_file = root / "pg_matrix.tsv"
    pr_file = root / "pr_matrix.tsv"

    meta = read_metadata(meta_file)
    pg = read_protein(pg_file, meta)

    peptides_features = make_feature_from_peptide(pg, pr_file, audit=dict())
    print("肽段特征矩阵形状:", peptides_features.shape, file=sys.stderr)

    sample_features = make_feature_from_sample(meta)
    print("非QC样本设计矩阵形状:", sample_features.shape, file=sys.stderr)
    print(sample_features.head())



def check_help():
    """检查重标肽段筛选。"""
    from data.read_file import read_metadata
    from data.files import resolve_file
    from data.help_methods import resolve_method

    root = Path(__file__).parent.parent / "input" / "dyf"
    meta = read_metadata(root / "metadata.xlsx")
    helps_file = resolve_file(
        root, "Accurate_Quantification_Report_v4_HELPsTest_filtered.xlsx"
    )

    _, specs = resolve_method("p8_7_complete_all")
    heavy = processing_helps(helps_file, "Peptide_Long", meta, *specs)
    print("HELP 矩阵形状:", heavy.shape, file=sys.stderr)
    print("HELP 提取统计:", heavy.attrs["HELP_extraction"], file=sys.stderr)
    print("逐肽段统计前 5 行:", file=sys.stderr)
    print(help_statistics(heavy).head(5), file=sys.stderr)



def check_prepare():
    """在临时目录检查预处理输出。"""
    inputs = Path(__file__).parent.parent / "input"
    info = load_info(inputs / "data_info.json", inputs)
    options = {
        "precursors": True,
        "min_study": 3,
        "helps": "p8_7_complete_all",
        "seed": 12007,
    }

    for name, cfg in info.items():
        out = Path(tempfile.mkdtemp()) / name
        pgT, meta, help_log, features = prepare(inputs / name, cfg, options, out)
        print(f"===== {name} =====")
        print(
            "pgT",
            pgT.shape,
            "| features",
            None if features is None else features.shape,
            "| help",
            None if help_log is None else help_log.shape,
        )
        print("产出:", sorted(p.name for p in out.iterdir()))



def check_missingness():
    """检查自然缺失分类。"""
    from data.files import read_matrix

    # 用 dyf 数据集的肽段矩阵做一次三分类演示。
    root = Path(__file__).parent.parent / "input" / "dyf"
    pr_file = root / "pr_matrix.tsv"
    pr = read_matrix(pr_file)
    print("肽段矩阵形状:", pr.shape, file=sys.stderr)

    # 缺失分类算法假设 log2 尺度：先把 0/负值视为未观测转 NaN，再 log2。
    from data.read_file import read_metadata

    meta = read_metadata(root / "metadata.xlsx")
    sample_cols = [c for c in pr.columns if c in meta.index]
    pr_log2 = pr.copy()
    for c in sample_cols:
        pr_log2[c] = np.log2(pd.to_numeric(pr[c], errors="coerce").where(lambda s: s.gt(0)))

    combined, mapping, protein_level, boundary = classify_missingness(
        pr_log2,
        precursor_col="Precursor.Id",
        protein_col="Protein.Group",
        sample_cols=sample_cols,
        aggregate_to_protein=True,
    )
    print("丰度阈值 decision_boundary:", boundary, file=sys.stderr)
    print("前体级三分类计数:", file=sys.stderr)
    print(combined.replace("", pd.NA).stack().value_counts(dropna=True), file=sys.stderr)
    if protein_level is not None:
        print("蛋白级三分类掩码形状:", protein_level.shape, file=sys.stderr)
        print("蛋白级三分类计数:", file=sys.stderr)
        print(protein_level.replace("", pd.NA).stack().value_counts(dropna=True), file=sys.stderr)



def check_results_log():
    """检查表格和图片日志。"""
    captions = pd.DataFrame(
        {"Description": ["火山图，展示差异蛋白分布。", "PCA 图，展示样本聚类。"]},
        index=["volcano", "pca"],
    )
    descriptions = pd.DataFrame(
        {
            "Description": [
                "差异蛋白统计表，包含 logFC、p 值、FDR 及方向。",
                "缺失机制汇总表，记录 MNAR/MCAR 比例。",
            ],
            "Columns": [
                "Protein, logFC, p_value, FDR, direction",
                "mechanism, n_missing, ratio",
            ],
        },
        index=["de_table", "missing_table"],
    )

    with tempfile.TemporaryDirectory() as tmp:
        fig_path = os.path.join(tmp, "volcano.png")
        log_figure(captions, "volcano", fig_path, addition="；按 FDR<0.05 着色")

        de_path = os.path.join(tmp, "de_table.csv")
        log_table(descriptions, "de_table", de_path)

        miss_path = os.path.join(tmp, "missing_table.csv")
        log_table(
            descriptions,
            "missing_table",
            miss_path,
            addition="；按 mechanism 分组",
            columns=["mechanism", "n_missing", "ratio"],
        )

        for name in ["Figure_log.txt", "Table_log.txt"]:
            path = os.path.join(tmp, name)
            print(f"===== {name} =====")
            print(open(path, encoding="utf-8").read())
