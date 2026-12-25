"""可选读取已有模型诊断，缺少原生诊断时仍可评估标准矩阵。"""
import json
import pandas as pd

from data.verify import verify
from .quality import summarize


def diagnostics(folder, y, meta, repeat):
    """收集运行状态、固定技术基线和遮蔽结果。

    Args:
        folder: 单条流程的工作目录。
        y: 筛选后的标准矩阵。
        meta: 同序进样元数据。
        repeat: 是否有跨板重复。
    """
    result = {}
    for status in folder.glob("*/fit/run_status.json"):
        result["status"] = json.loads(status.read_text(encoding="utf8"))
        primary = status.parent / "primary"
        baseline = primary / "fixed_T0_normalized.csv"
        if baseline.exists():
            fixed = pd.read_csv(baseline, index_col=0)
            verify(y, fixed)
            result["fixed"] = summarize(fixed, meta, repeat=repeat)
        audit = primary / "study_transfer_audit.json"
        if audit.exists():
            info = json.loads(audit.read_text(encoding="utf8"))
            result["transfer"] = {k: info.get(k) for k in ("attempted", "accepted")}
        held = primary / "heldout.csv"
        if held.exists():
            table = pd.read_csv(held)
            selected = table.loc[table.model.eq("Selected predictor")]
            result["holdout"] = json.loads(selected.to_json(orient="records"))
    return result
