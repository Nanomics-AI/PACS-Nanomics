"""按实验快照中的阶段和算法标识维护报告文案。"""
from html import escape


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


def algorithm_summary(snapshot, stages):
    """按实际发布阶段展示算法，没有配置说明的步骤仍展示其标识。"""
    options = snapshot["options"]
    parts = []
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
    if "rank" in options and stages.stage.str.endswith("/corrected").any():
        rank = "自动选择" if options["rank"] == "auto" else escape(str(options["rank"]))
        parts.append(f"<p>模型秩设置为 {rank}。各方法的内部验证误差仅用于本方法选秩。</p>")
    return "".join(parts)
