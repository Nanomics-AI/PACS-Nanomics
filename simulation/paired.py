"""从已经生成的掩码独立拟合两条流程，完整结果可供论文分析直接读取。"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from uuid import uuid4

import pandas as pd
from threadpoolctl import threadpool_limits

from data.simulation import inputs, fingerprint
from models.baseline_normalization import normalize
from models.omicsGMF import adapter
from models.presets import experiment_options
from pipeline.runtime import runtime
from .factorial import run_arm
from .sim_imputation import read_mask


def fit_reference(root, case):
    """单轮完成后发布 R 输出，失败目录留作诊断。"""
    y, meta, _, features, cfg = inputs(root)
    masked = y.mask(read_mask(root / "masks", case, y, meta).ne(0))
    folder = root / case / "omicsGMF"
    dest = folder / "omicsGMF"
    digest = fingerprint(masked)
    options = cfg["options"]
    use_features = options.get("feature_covariates", {}).get("omicsGMF", False)
    if dest.exists():
        if (dest / "feature_covariates.csv").exists() != use_features:
            raise ValueError(f"{case} 的 omicsGMF 协变量设置与快照不一致")
        if (dest / "input.sha256").read_text() != digest:
            raise ValueError(f"{case} 遮蔽输入已变化")
        return
    work = folder / f"pending_{uuid4().hex}"
    adapter.run(normalize(masked, "center-median"), meta, work, options["seed"], options["rank"], True,
                features=features if use_features else None)
    (work / "input.sha256").write_text(digest)
    work.rename(dest)


def fit_one(root, case, method, tools):
    """各进程独立设置运行时，限制单次矩阵运算的线程数。"""
    runtime.set(tools)
    with threadpool_limits(limits=1):
        if method == "PACS3":
            run_arm((root, case, method))
        else:
            fit_reference(root, case)
    print(root.parents[1].name, case, method, "完成", flush=True)


def resume(roots, workers, methods):
    """逐个掩码轮换数据集，单轮失败不阻断其他轮次。"""
    if len({root.resolve() for root in roots}) != len(roots) or len(set(methods)) != len(methods):
        raise ValueError("不能重复提交同一模拟目录或方法")
    tasks = []
    for root in roots:
        cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
        if cfg["options"]["rank"] != "auto" or cfg["options"]["pipelines"] != experiment_options()["pipelines"]:
            raise ValueError(f"{root} 需要双方法自动选秩预设")
        design = pd.read_csv(root / "masks/design.csv").sort_values(["repeat", "case"])
        if not design.case.is_unique or not design.case.str.fullmatch(r"mask_\d+_\d+").all():
            raise ValueError("掩码编号无效或重复")
        tasks.extend((i, root, case) for i, case in enumerate(design.case))
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fit_one, root, case, method, runtime.get()): (root, case, method)
                for _, root, case in sorted(tasks) for method in methods}
        for job in as_completed(jobs):
            if job.exception() is not None:
                failures.append(jobs[job])
                print(jobs[job], repr(job.exception()), flush=True)
    if failures:
        raise RuntimeError(f"下列拟合失败，检查日志后可续跑 {failures}")
