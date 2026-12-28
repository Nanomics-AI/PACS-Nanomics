"""在指定 Python 解释器中执行 PACS 核心计算。"""
import csv
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from pipeline.runtime import runtime
from .adaptive import CANDIDATES, calibrate
from .algorithm import align_helps
from .routine_qc_calibration import correct

HELPS_METHODS = ("normalization-only", *CANDIDATES)


def predict_qc(raw, h, split, seed, method):
    """在指定训练 QC 上拟合一次归一化，供外部留板评估。

    Args:
        raw: 仅含 QC 的进样 × 蛋白矩阵。
        h: 与 raw 同序的重标肽表。
        split: 已将测试板角色设为 evaluation 的元数据。
        seed: 训练集内部选模种子。
        method: 归一化方案。
    """
    if method == "normalization-only":
        result, _, selected, _ = correct(raw, h, split, seed)
        return result, selected
    diagnostics = {}
    offset, _, _ = calibrate(raw, h, split, seed, method, diagnostics)
    scores = diagnostics["help_scores"]
    names = scores.loc[scores.selected, "method"].unique()
    return raw - offset, names[0] if len(names) else "No correction"


def run(y, meta, helps, features, out, seed, impute, *, basic=False, rank="auto", variant="normalization-only", conditional=False, qc_policy=None, adjust_coverage=False, research=False):
    """返回校正后的观测表和可选的 Study 插补表。

    Args:
        y: 运行 × 蛋白的 log2 丰度表。
        meta: 运行元数据，同材料重复测量共享 material_id。
        helps: log2 重标肽段 × 进样表，也可传预处理后的转置表。
        features: 可选的蛋白协变量表。
        out: 本次拟合的独立目录。
        seed: 分折随机种子。
        impute: 是否插补 Study 缺失值。
        basic: 仅使用固定 QC 校正。
        rank: 联合模型潜在维数。
        variant: 归一化特征方案。
        conditional: 是否启用检出概率修正。
        qc_policy: 配对消融的 QC 权重策略，省略时保留原流程。
        adjust_coverage: 仅对单次测量校正组内检出率关联。
        research: 启用板分解和随机漏检收缩。
    """
    if helps is None:
        raise ValueError("PACS 需要 HELP 数据")
    inputs = out / "inputs"
    inputs.mkdir(parents=True)
    y.T.rename_axis("protein_id").to_csv(inputs / "protein.csv")
    align_helps(helps, y.index).T.rename_axis("help_id").to_csv(inputs / "help.csv")
    cols = ["role", "material_id"]
    if not basic:
        cols.append("plate")
    if not basic and "biological_group" in meta:
        cols.append("biological_group")
    if "spike_log2" in meta:
        cols.append("spike_log2")
    meta[cols].rename_axis("run_id").to_csv(inputs / "metadata.csv")
    if not basic and features is not None:
        features.rename_axis("protein_id").to_csv(inputs / "feature_covariates.csv")
    cmd = [runtime.get().pacs_python, "-m", "models.pacs.adapter", str(out.resolve()),
           str(seed), str(int(impute)), str(int(basic)), str(rank), variant, str(int(conditional)), qc_policy or "", str(int(adjust_coverage)), str(int(research))]
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (out / "run.log").open("wb") as log:
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    primary = out / "fit/primary"
    observed = _read_table(primary / "normalized_observed.csv")
    if not basic:
        observed.attrs["normalization_only_path"] = primary / "fixed_T0_normalized.csv"
    prediction = _read_table(primary / "study_imputed.csv") if impute else None
    return observed, prediction


def _read_table(path):
    """保留前导零及字面值NA，仅将空强度读为缺失。

    Args:
        path: 输入矩阵路径。
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return table.set_index(table.columns[0]).replace("", float("nan")).astype(float)


def _read_input(path, *, features=False):
    """按原版数值解析顺序读取输入，保持 GMF 的浮点计算起点。

    Args:
        path: 蛋白、HELP 或协变量文件。
        features: 是否为以蛋白为行的协变量表。
    """
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    if len(set(header[1:])) != len(header) - 1:
        raise ValueError(f"输入存在重复列名，{path.name}")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table = table.set_index(table.columns[0])
    if features:
        # 原版先写出数值协变量，再由 GMF 读回。内存往返保留其舍入方式。
        numeric = table.apply(pd.to_numeric)
        return pd.read_csv(StringIO(numeric.to_csv()), dtype={"protein_id": str},
                           keep_default_na=False).set_index("protein_id")
    return table.T.replace(["", "NA", "NaN", "nan", "N/A", "null"], float("nan")).apply(pd.to_numeric).astype(float)


def _execute(out, seed, impute, basic, rank, variant, conditional, qc_policy, adjust_coverage, research):
    """在独立解释器中拟合并写出所需矩阵。

    Args:
        out: 本次拟合目录。
        seed: 分折种子。
        impute: 是否插补。
        basic: 是否仅做QC校正。
        rank: 联合模型潜在维数。
        variant: 归一化特征方案。
        conditional: 是否启用检出概率修正。
        qc_policy: 配对消融的 QC 权重策略，省略时保留原流程。
        adjust_coverage: 仅对单次测量校正组内检出率关联。
        research: 启用板分解和随机漏检收缩。
    """
    from .algorithm import fit

    inputs = out / "inputs"
    y = _read_input(inputs / "protein.csv").rename_axis("run_id")
    helps = _read_input(inputs / "help.csv")
    meta = pd.read_csv(inputs / "metadata.csv", dtype=str, keep_default_na=False).set_index("run_id")
    feature_path = inputs / "feature_covariates.csv"
    features = _read_input(feature_path, features=True) if feature_path.exists() else None
    diagnostics = {}
    observed, prediction, baseline = fit(y, meta, helps, features, seed, impute, basic,
                                        rank=rank, diagnostics=diagnostics, variant=variant, conditional=conditional,
                                        qc_policy=qc_policy, adjust_coverage=adjust_coverage, research=research)
    primary = out / "fit/primary"
    primary.mkdir(parents=True)
    for name, table in diagnostics.items():
        table.to_csv(primary / f"{name}.csv")
    observed.to_csv(primary / "normalized_observed.csv")
    if not basic:
        baseline.to_csv(primary / "fixed_T0_normalized.csv")
    if prediction is not None:
        prediction.to_csv(primary / "study_imputed.csv")


if __name__ == "__main__":
    rank = "auto" if sys.argv[5] == "auto" else int(sys.argv[5])
    _execute(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])), bool(int(sys.argv[4])),
             rank, sys.argv[6], bool(int(sys.argv[7])), sys.argv[8] or None,
             bool(int(sys.argv[9])), bool(int(sys.argv[10])))
