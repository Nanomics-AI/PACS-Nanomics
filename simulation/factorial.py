"""同一遮蔽输入下交叉比较 HELPS 特征和 QC 权重，保留两种插补供配对复核。"""
from concurrent.futures import ProcessPoolExecutor
from data.simulation import inputs, fingerprint
import json
from pathlib import Path

import numpy as np
import pandas as pd

from simulation.sim_imputation import read_mask
from models.pacs.algorithm import fit


# 两因素设计的各组使用相同的岭惩罚与选秩规则。
ARMS = {
    "Base": ("normalization-only", "fixed"),
    "Features": ("helps-adaptive", "fixed"),
    "Weight": ("normalization-only", "adaptive"),
    "Both": ("helps-adaptive", "adaptive"),
}


def run_arm(task):
    """拟合一个掩码的一个消融组，同时保存有无检出修正的预测。

    Args:
        task: 模拟根目录、掩码名和消融组。原子发布完整结果，允许断点续算。
    """
    root, case, arm = task
    y, meta, h, features, cfg = inputs(root)
    masked = y.mask(read_mask(root / "masks", case, y, meta).ne(0))
    digest = fingerprint(masked)
    folder = root / "factorial" / case
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (arm + ".npz")
    if path.exists():
        with np.load(path) as old:
            if old["digest"].item() != digest:
                raise ValueError(f"{case} 的遮蔽输入已变化")
        return
    research = arm in ("PACS3", "Fixed3")
    single = not cfg["data"]["repeat"]
    if research:
        variant = "helps-adaptive"
        policy = ("fixed" if arm == "Fixed3" else "pooled") if single else "adaptive"
    else:
        variant, policy = ARMS[arm]
    options = cfg["options"]
    diag = {}
    corrected, filled, _ = fit(masked, meta, h, features, seed=options["seed"], rank=options["rank"],
                               impute=True, conditional=True, variant=variant, qc_policy=policy,
                               diagnostics=diag, adjust_coverage=research and single, research=research)
    observed = corrected.loc[filled.index]
    joint = observed.fillna(diag.get("joint_prediction", filled))
    offsets = diag["technical_offsets"].loc[filled.index]
    np.testing.assert_allclose((observed + offsets).to_numpy(), masked.loc[filled.index].to_numpy(),
                               rtol=0, atol=1e-8)
    if not diag["penalties"].delta_ridge.eq(32).all():
        raise ValueError("消融组的岭惩罚发生变化")
    missing = observed.isna().to_numpy()
    # 只保留 Study 预测及缺失位上的偏移，观测位偏移可由原始输入减校正值恢复。
    extras = {}
    if "rank_selection" in diag:
        scores = diag["rank_selection"]
        extras["rank_selection"] = scores.to_records(index=False, column_dtypes={"failure": "U512"})
    if research:
        # 同一模型均值分别应用原版与收缩版 Conditional，使插补效应可单独检验。
        old = joint.to_numpy()[missing].copy()
        if "untempered_shift" in diag:
            old[np.isfinite(old)] -= diag["untempered_shift"]["shift"].to_numpy()
        extras["original_conditional"] = old
        if single:
            extras["separation"] = diag["separation"].to_numpy()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, digest=digest, joint=joint.to_numpy(), conditional=filled.to_numpy()[missing],
                 offsets=offsets.to_numpy()[missing], weight=diag["penalties"].qc_weight.to_numpy(),
                 delta_beta=diag["delta_beta"].to_numpy(), **extras)
    tmp.replace(path)
    print(root.parents[1].name, case, arm, flush=True)


def benchmark(root, workers, *, validation=False, fixed=False):
    """逐轮交错安排四组完整拟合，便于断点续算。

    Args:
        root: 已用参考模型生成的插补目录。
        workers: 并发拟合进程数。
        validation: 在新掩码上配对拟合研究版和上轮双项版。
        fixed: 仅计算单次测量的固定权重消融。
    """
    if workers < 1:
        raise ValueError("workers 必须为正数")
    root = Path(root)
    design = pd.read_csv(root / "masks/design.csv").sort_values(["repeat", "case"])
    if validation:
        # 重复测量的联合模型没有改动，已有的同拟合修正前结果即为上一版。
        repeated = json.loads((root / "config.json").read_text(encoding="utf8"))["data"]["repeat"]
        if fixed and repeated:
            raise ValueError("固定锚定消融只对单次测量开放")
        arms = ["PACS3"] if repeated else ["PACS3", "Both"]
        if fixed:
            arms = ["Fixed3"]
    else:
        arms = ARMS
    tasks = [(root, case, arm) for case in design.case for arm in arms]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(run_arm, tasks):
            pass
