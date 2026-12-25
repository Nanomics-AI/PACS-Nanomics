import json
import os
from pathlib import Path
import subprocess
from runtime import runtime

import pandas as pd


def run(y, meta, helps, features, out, seed, impute, *, basic=False):
    """由同一次拟合产生技术校正后的观测值和可选的研究样本预测。"""
    if helps is None:
        raise ValueError("PACS 需要 HELP 数据")
    app = Path(__file__).parent / "PACS_2.6.6_Implementation" / "pacs_app"
    inputs = out / "inputs"
    inputs.mkdir(parents=True)
    cfg = json.loads((app / "templates/input_settings.json").read_text(encoding="utf8"))
    cfg.update(protein_scale="log2", help_scale="log2", seed=seed)
    y.T.rename_axis("protein_id").to_csv(inputs / "protein.csv")
    helps.T.rename_axis("help_id").to_csv(inputs / "help.csv")
    cols = ["role", "material_id", "plate", "biological_group"]
    meta[cols].rename_axis("run_id").to_csv(inputs / "metadata.csv")
    if features is not None:
        cfg["feature_file"] = "feature_covariates.csv"
        features.rename_axis("protein_id").to_csv(inputs / cfg["feature_file"])
    (inputs / "input_settings.json").write_text(json.dumps(cfg), encoding="utf8")
    mode = "joint-imputation" if impute else "joint-normalization"
    if basic:
        mode = "normalization-only"
    cmd = [runtime.get().pacs_python, str(app / "run_pacs.py"),
           "--input", "inputs", "--profile", "routine-qc", "--mode", mode, "--output", "fit"]
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (out / "run.log").open("wb") as log:
        subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    primary = out / "fit/primary"
    observed = pd.read_csv(primary / "normalized_observed.csv", index_col=0)
    # 联合模式在更新前保存了与单独基础归一化相同的观测矩阵。
    if not basic:
        observed.attrs["normalization_only_path"] = primary / "fixed_T0_normalized.csv"
    prediction = pd.read_csv(primary / "study_imputed.csv", index_col=0) if impute else None
    return observed, prediction


