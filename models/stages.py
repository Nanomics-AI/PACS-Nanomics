"""按配置串联矩阵变换，模型细节由各自的适配器处理。"""
import pandas as pd

from data.files import require
from data.verify import verify
from .pacs import adapter as pacs
from .omicsGMF import adapter as gmf


def median_normalize(y):
    """将各进样的 log2 中位数移至总体中位数。参数 y 为进样 × 蛋白矩阵。"""
    med = y.median(axis=1)
    require(med.notna().all(), "存在无观测进样")
    return y.sub(med - med.median(), axis=0)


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
        require(set(steps) <= set(fields), f"未知阶段 {set(steps) - set(fields)}")
        steps = [steps.get(field) for field in fields]
    norm, correction, impute = steps
    # 只为历史运行快照保留旧名称的行为。
    if norm == "pacs-basic":
        norm = "normalization-only"
    if norm == "pacs" and correction is None:
        norm, correction = "normalization-only", "joint-normalization"
        if impute == "pacs":
            impute = "joint-imputation"
    require(norm in (None, "median", "normalization-only", "pacs"), f"未知归一化方法 {norm}")
    require(correction in (None, "joint-normalization", "omicsGMF"), f"未知校正方法 {correction}")
    require(impute in (None, "joint-imputation", "omicsGMF"), f"未知插补方法 {impute}")
    if correction == "joint-normalization":
        require(norm == "normalization-only", "联合校正需要 normalization-only")
        require(impute in (None, "joint-imputation"), "联合校正后仅支持原生联合插补")
    if impute == "joint-imputation":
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
    norm, correction, impute = parse_steps(steps)
    folder.mkdir()
    current = y
    if correction == "joint-normalization":
        # 三个原生模式共享同一次拟合，不能把已校正的矩阵送回 PACS。
        current, prediction = pacs.run(
            y, meta, helps, features, folder / "pacs", options["seed"],
            impute == "joint-imputation", basic=False)
        baseline = pd.read_csv(current.attrs["normalization_only_path"], index_col=0)
        verify(y, baseline)
        verify(baseline, current)
        yield "normalized", baseline
        yield "corrected", current
    elif norm:
        if norm == "median":
            current = median_normalize(y)
        else:
            current, prediction = pacs.run(
                y, meta, helps, features, folder / "pacs", options["seed"],
                False, basic=norm == "normalization-only")
        verify(y, current)
        yield "normalized", current
    if correction == "omicsGMF" or impute == "omicsGMF":
        adjusted, prediction = gmf.run(
            current, meta, folder / "omicsGMF", options["seed"], options["rank"],
            impute == "omicsGMF", correct=bool(correction))
        if correction:
            verify(current, adjusted)
            current = adjusted
            yield "corrected", current
    if impute:
        yield "imputed", fill_study(current, meta, prediction)


