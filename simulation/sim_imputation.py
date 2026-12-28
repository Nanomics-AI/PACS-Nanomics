"""复用论文 R 函数，模拟缺失与模型拟合相互独立。"""
import gzip
from pipeline.runtime import runtime
from metrics.results_log import save_table
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd


def simulate(y, meta, spec, folder):
    """为全部算法生成唯一一套遮蔽位置。

    Args:
        y: 筛选后的原始 log2 进样 × 蛋白矩阵。
        meta: 与矩阵同序的元数据，只有研究进样参与遮蔽。
        spec: 含 seed、mistot、mnar、repeats 的模拟配置。
        folder: 本次模拟的独立目录。
    """
    weights = spec["mnar"]
    repeats = spec["repeats"]
    if not (0 < spec["mistot"] < 1 and type(repeats) is int and repeats > 0
            and weights and len(set(weights)) == len(weights)
            and all(0 <= w <= 1 for w in weights)):
        raise ValueError("缺失率应在 (0,1)，MNAR 参数应在 [0,1] 且不重复，重复次数须为正整数")
    if not meta.index.equals(y.index) or not y.index.is_unique or not y.columns.is_unique:
        raise ValueError("进样必须与元数据同序，进样和蛋白编号必须唯一")
    study = y.loc[meta.role.eq("study")]
    if study.count().sum() < 2 or np.isinf(study.to_numpy()).any():
        raise ValueError("模拟需要至少两个有效观测，不能含无穷值")
    folder = Path(folder)
    folder.mkdir(parents=True)
    study.index.to_frame(index=False, name="sample_id").to_csv(folder / "samples.csv", index=False)
    study.columns.to_frame(index=False, name="protein_id").to_csv(folder / "proteins.csv", index=False)
    study.to_numpy(dtype="<f8").tofile(folder / "study.bin")
    script = Path(__file__).resolve().parent
    # 固化本轮脚本，并避免 Windows 版 R 在参数中解析中文路径。
    for filename in ("simulate.R", "Impute_MAR_MNAR.R"):
        shutil.copyfile(script / filename, folder / filename)
    cmd = runtime.get().r_command(masks=True) + ["--vanilla", "simulate.R",
           "Impute_MAR_MNAR.R", str(study.shape[1]), str(len(study)),
           str(spec["seed"]), str(spec["mistot"]), str(repeats), *map(str, weights)]
    with (folder / "simulation.log").open("wb") as log:
        subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = []
    for j, weight in enumerate(weights, 1):
        for i in range(1, repeats + 1):
            key = f"mask_{j:02d}_{i:03d}"
            mask = read_mask(folder, key, y, meta)
            mcar, mnar = (int((mask == k).to_numpy().sum()) for k in (1, 2))
            rows.append(dict(case=key, repeat=i, mnar_weight=weight, mcar_count=mcar,
                             mnar_count=mnar, observed=int(study.count().sum()),
                             actual_rate=(mcar + mnar) / study.count().sum()))
    table = pd.DataFrame(rows)
    save_table(table, folder / "design.csv")
    return table


def read_mask(folder, key, y, meta):
    """还原到全矩阵的掩码。0 保留，1 为 MCAR，2 为 MNAR。

    Args:
        folder: 模拟目录，key 为 design.csv 的 case。
        y: 原始观测矩阵，meta 为同序元数据。
    """
    study = meta.role.eq("study")
    for file, index in [("samples", y.index[study]), ("proteins", y.columns)]:
        ids = pd.read_csv(Path(folder) / f"{file}.csv", dtype=str, keep_default_na=False).iloc[:, 0]
        if ids.tolist() != index.astype(str).tolist():
            raise ValueError(f"{key} 的 {file} 与当前输入不匹配")
    with gzip.open(Path(folder) / f"{key}.bin.gz", "rb") as fp:
        codes = np.frombuffer(fp.read(), dtype=np.uint8).reshape(study.sum(), y.shape[1])
    mask = pd.DataFrame(0, index=y.index, columns=y.columns, dtype=np.uint8)
    mask.loc[study] = codes
    if (codes > 2).any() or (mask.ne(0) & y.isna()).to_numpy().any():
        raise ValueError(f"{key} 含未知机制或误遮蔽了自然缺失")
    return mask
