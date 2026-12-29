"""按配置串联矩阵变换，模型细节由各自的适配器处理。"""

import pandas as pd

from data.files import require
from data.verify import verify
from .baseline_normalization import METHODS, median_normalize, normalize
from .pacs import adapter as pacs

HELPS_METHODS = pacs.HELPS_METHODS


def fill_study(y, meta, prediction):
    """只填研究样本的原缺失位。

    Args:
        y: 待填补的观测矩阵。
        meta: 同序元数据。
        prediction: 全部或仅研究进样的预测结果。
    """
    study = y.loc[meta.role.eq("study")]
    if prediction.index.equals(y.index):
        prediction = prediction.loc[study.index]
    verify(study, prediction, imputed=True)
    result = y.copy()
    result.loc[study.index] = study.fillna(prediction)
    verify(y, result, imputed=True)
    return result


def parse_steps(steps):
    """允许使用三个有名称的阶段，也能重跑旧的三项列表快照。"""
    if isinstance(steps, dict):
        fields = ("normalize", "correct", "impute")
        unknown = set(steps) - set(fields) - {"qc_policy", "research"}
        require(not unknown, f"未知阶段 {unknown}")
        if "research" in steps:
            require(
                type(steps["research"]) is bool
                and steps.get("correct") == "joint-normalization",
                "research 仅用于 PACS 联合拟合，需为布尔值",
            )
        if "qc_policy" in steps:
            require(
                steps.get("correct") == "joint-normalization"
                and steps["qc_policy"] in ("fixed", "adaptive", "pooled"),
                "qc_policy 仅用于 PACS 联合拟合，须为 fixed、adaptive 或 pooled",
            )
        steps = [steps.get(field) for field in fields]
    norm, correction, impute = steps
    # 只为历史运行快照保留旧名称的行为。
    if norm == "pacs-basic":
        norm = "normalization-only"
    if norm in (*HELPS_METHODS, "pacs", "helps", "HELPs", "HELPS"):
        require(
            correction in (None, "joint-normalization") and impute != "omicsGMF",
            "HELPs 只能与 PACS 联合使用，不能接 omicsGMF 校正或插补。"
            "请使用 HELPs + PACS 或 center-median + omicsGMF。",
        )
    if norm == "pacs" and correction is None:
        norm, correction = "normalization-only", "joint-normalization"
        if impute == "pacs":
            impute = "joint-imputation"
    require(
        norm in (None, *METHODS, "median", *HELPS_METHODS, "pacs"),
        f"未知归一化方法 {norm}",
    )
    require(
        correction in (None, "joint-normalization", "omicsGMF"),
        f"未知校正方法 {correction}",
    )
    require(
        impute in (None, "joint-imputation", "conditional", "omicsGMF"),
        f"未知插补方法 {impute}",
    )
    if correction == "joint-normalization":
        require(norm in HELPS_METHODS, "联合校正需要 normalization-only 或研究版 HELPS")
        require(
            impute in (None, "joint-imputation", "conditional"),
            "联合校正后仅支持原生联合插补",
        )
    if impute in ("joint-imputation", "conditional"):
        require(correction == "joint-normalization", "联合插补需要 joint-normalization")
    return norm, correction, impute


def execute(tables, steps, options, folder):
    """联合模型只拟合一次，按顺序返回阶段名和标准矩阵。

    Args:
        tables: 进样丰度、元数据、HELP、蛋白协变量四元组。
        steps: 单条流程的归一化、校正、插补配置。
        options: 包含随机种子与秩的实验选项。
        folder: 单条流程的独立输出目录。
    """
    y, meta, helps, features = tables
    # 旧快照中只有 PACS 使用肽段协变量。
    switches = options.get("feature_covariates", {"PACS3": True, "omicsGMF": False})
    pacs_features = features if switches["PACS3"] else None
    norm, correction, impute = parse_steps(steps)
    folder.mkdir()
    current = y
    if correction == "joint-normalization":
        # 三个原生模式共享同一次拟合，不能把已校正的矩阵送回 PACS。
        research = isinstance(steps, dict) and steps.get("research", False)
        policy = steps.get("qc_policy") if isinstance(steps, dict) else None
        if research and meta.attrs["repeat"]:
            policy = "adaptive"
        current, prediction = pacs.run(
            y,
            meta,
            helps,
            pacs_features,
            folder / "pacs",
            options["seed"],
            bool(impute),
            basic=False,
            rank=options.get("rank", "auto"),
            variant=norm,
            conditional=impute == "conditional",
            qc_policy=policy,
            research=research,
            adjust_coverage=(research or options.get("single_coverage", False))
            and not meta.attrs["repeat"],
        )
        baseline = pd.read_csv(current.attrs["normalization_only_path"], index_col=0)
        verify(y, baseline)
        verify(baseline, current)
        yield "normalized", baseline
        yield "corrected", current
    elif norm:
        if norm in METHODS or norm == "median":
            current = normalize(y, "center-median" if norm == "median" else norm)
        else:
            current, prediction = pacs.run(
                y,
                meta,
                helps,
                pacs_features,
                folder / "pacs",
                options["seed"],
                False,
                basic=norm in HELPS_METHODS,
                rank=options.get("rank", "auto"),
                variant=norm if norm in HELPS_METHODS else "normalization-only",
            )
        verify(y, current)
        yield "normalized", current
    if correction == "omicsGMF" or impute == "omicsGMF":
        from .omicsGMF import adapter as gmf

        adjusted, prediction = gmf.run(
            current,
            meta,
            folder / "omicsGMF",
            options["seed"],
            options["rank"],
            impute == "omicsGMF",
            correct=bool(correction),
            features=features if switches["omicsGMF"] else None,
        )
        if correction:
            verify(current, adjusted)
            current = adjusted
            yield "corrected", current
    if impute:
        yield "imputed", fill_study(current, meta, prediction)
