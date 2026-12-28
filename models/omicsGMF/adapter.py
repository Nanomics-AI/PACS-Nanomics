"""隔离 Python 与 R 的矩阵交换和运行环境。"""
import shutil
from pipeline.runtime import runtime
from pathlib import Path
import subprocess

import pandas as pd


def run(y, meta, out, seed, rank, impute, *, correct=True, features=None):
    """拟合一次，返回同一尺度的观测值及可选预测。

    Args:
        y: 进样 × 蛋白的 log2 矩阵。
        meta: 同序进样信息，无分组时 biological_group 仅含角色。
        out: 本次拟合的独立目录。
        seed: R 随机种子。
        rank: 潜在成分数。
        impute: 是否输出预测矩阵。
        correct: 是否减去中心化板效应。
        features: 按蛋白编号索引的肽段理化协变量。
    """
    if not y.index.equals(meta.index):
        raise ValueError("omicsGMF 输入进样顺序不一致")
    out.mkdir(parents=True)
    if features is not None:
        if not features.index.is_unique or set(features.index) != set(y.columns):
            raise ValueError("omicsGMF 蛋白协变量编号与蛋白表不一致")
        features.loc[y.columns].rename_axis("protein_id").to_csv(out / "feature_covariates.csv")
    y.to_csv(out / "matrix.csv")
    design = meta[["plate", "role"]].copy()
    if not meta.biological_group.equals(meta.role):
        design["biological_group"] = meta.biological_group
    design.to_csv(out / "metadata.csv")
    script = Path(__file__).with_name("fit.R")
    # 在结果目录启动 R，允许项目目录和输出目录位于不同磁盘。
    shutil.copyfile(script, out / script.name)
    tools = runtime.get()
    mode = "only" if not correct else ("yes" if impute else "no")
    cmd = tools.r_command() + ["--vanilla", script.name, ".", str(seed), str(rank), mode]
    if tools.gmf_library:
        cmd.append(tools.gmf_library)
    log_path = out / "run.log"
    with log_path.open("wb") as log:
        process = subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"omicsGMF 退出码 {process.returncode}，请查看 {log_path}")
    observed = pd.read_csv(out / "adjusted.csv", index_col=0)
    prediction = pd.read_csv(out / "predicted.csv", index_col=0) if impute else None
    return observed, prediction
