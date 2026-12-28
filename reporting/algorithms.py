"""按实验快照中的阶段和算法标识维护报告文案。"""
from html import escape

import pandas as pd


FEATURE_NAMES = {
    "peptide_length": "肽段长度",
    "peptide_GRAVY": "平均疏水性（GRAVY）",
    "precursor_charge": "前体电荷",
    "unmodified_mz": "未修饰肽段质荷比",
}


STEP_DESCRIPTIONS = {
    "normalize": {
        "helps-adaptive": "利用 HELPs 特征估计进样间的强度偏移。",
        "center-median": "按进样对 log₂ 蛋白丰度做中位数中心化，使各进样的丰度中心对齐。",
    },
    "correct": {
        "joint-normalization": "联合模型结合 QC 校准信息估计技术偏移，从观测丰度中扣除偏移。",
        "omicsGMF": "在广义矩阵分解中估计技术协变量效应，扣除对应偏移后输出校正矩阵。",
    },
    "impute": {
        "conditional": "使用联合模型的条件预测值填补可估计的缺失位置。",
        "omicsGMF": "使用矩阵分解模型的预测值填补可估计的缺失位置。",
    },
}


def algorithm_summary(snapshot, stages, run):
    """按实际发布阶段展示算法，没有配置说明的步骤仍展示其标识。"""
    options = snapshot["options"]
    parts = []
    criteria = []
    steps = [("normalized", "normalize", "归一化"), ("corrected", "correct", "校正"),
             ("imputed", "impute", "插补")]
    for method, config in options["pipelines"].items():
        flow, descriptions = [], []
        for stage, key, label in steps:
            if f"{method}/{stage}" not in stages.stage.values:
                continue
            value = config[key]
            flow.append(f"{label}（{escape(str(value))}）")
            if value in STEP_DESCRIPTIONS[key]:
                descriptions.append(escape(STEP_DESCRIPTIONS[key][value]))
        if flow:
            parts.append(f"<h3>{escape(method)}</h3><p>{' → '.join(flow)}</p>")
            if descriptions:
                parts.append(f"<p>{''.join(descriptions)}</p>")
            correction = config.get("correct")
            if correction == "joint-normalization":
                inputs = run / method / "pacs/inputs"
                criterion = "在 Study 中分别随机遮蔽和偏向低丰度遮蔽，按两次验证的平均均方根误差（Study RMSE）从低到高选择可收敛的秩"
            elif correction == "omicsGMF" or config.get("impute") == "omicsGMF":
                inputs = run / method / "omicsGMF"
                criterion = "在中位数中心化后的矩阵上，选择交叉验证平均均方误差（GMF CV MSE）最小的秩"
            else:
                continue
            if snapshot["data"].get("has_biogrp", True):
                covariates = "进样协变量包括板号（plate）和生物分组（biogrp）。"
            else:
                covariates = ("模型纳入板号（plate）以估计板效应。由于本数据集未提供生物分组，"
                              "模型使用进样类型（Study / QC）作为受保护的分组变量，"
                              "以保留研究样本与质控样本之间的丰度差异。")
            features = inputs / "feature_covariates.csv"
            detail = "未使用肽段理化协变量"
            if features.is_file():
                columns = pd.read_csv(features, nrows=0).columns[1:]
                detail = "肽段理化协变量包括" + "、".join(escape(FEATURE_NAMES.get(c, c)) for c in columns)
            parts.append(f"<p>{covariates}{detail}。</p>")
            criteria.append(f"{escape(method)} {criterion}。")
    if criteria and options.get("rank") == "auto":
        parts.append("<h3>自动选秩</h3><p>秩表示低秩模型中的潜在因子数。"
                     + "".join(criteria) + "内部误差仅用于各方法自身选秩，不用于跨方法比较。</p>")
    elif criteria and "rank" in options:
        parts.append(f"<p>模型秩固定为 {escape(str(options['rank']))}。</p>")
    return "".join(parts)
