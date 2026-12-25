"""比较指定输出，按数据集分图。只读取保存的指标，不重新拟合。"""
import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from .summary import load, plot_quality
else:
    from summary import load, plot_quality


def collect(manifests, dest):
    """合并阶段、校正前后变化、模型基线及原生遮蔽指标。

    Args:
        manifests: 运行目录、数据集目录或结果清单列表。
        dest: 新的比较报告目录。
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    stages, changes, validation = [], [], []
    seen = set()
    for path in manifests:
        result, root = load(path)
        key = result["dataset"], result["run"]
        if key in seen:
            continue
        seen.add(key)
        tags = dict(dataset=key[0], run=key[1])
        metrics = result["metrics"]
        stages.extend(dict(**tags, stage=k, **values) for k, values in metrics.items())
        for name in sorted({k.split("/")[0] for k in metrics if "/" in k}):
            native = result.get("native", {}).get(name, {})
            extra = dict(**tags, pipeline=name)
            validation.extend(dict(**extra, **row) for row in native.get("holdout", []))
            if not native and result.get("pacs", {}).get(name, {}).get("requested_mode") == "joint-imputation":
                old = root / name / "pacs/fit/primary/heldout.csv"
                if old.exists():
                    held = pd.read_csv(old)
                    validation.extend(held.loc[held.model.eq("Selected predictor")].assign(**extra).to_dict("records"))
            target = metrics.get(f"{name}/corrected", metrics.get(f"{name}/normalized"))
            if target is None:
                continue
            bases = {"filtered": metrics["filtered"]}
            if "fixed" in native:
                bases["fixed_T0"] = native["fixed"]
            for label, base in bases.items():
                row = dict(**extra, baseline=label, proteins=target["proteins"],
                           transfer_accepted=native.get("transfer", {}).get("accepted"))
                for which in ("qc", "study"):
                    col = f"median_{which}_cv_pct"
                    a, b = base.get(col), target.get(col)
                    row[f"{which}_reduction_pp"] = a-b if a is not None and b is not None else None
                changes.append(row)
    table = pd.DataFrame(stages)
    table.to_csv(dest / "stages.csv", index=False)
    if changes:
        pd.DataFrame(changes).to_csv(dest / "correction.csv", index=False)
    if validation:
        pd.DataFrame(validation).to_csv(dest / "pacs_holdout.csv", index=False)
    for dataset, block in table.groupby("dataset"):
        labels = block.run + " / " + block.stage
        plot_quality(block.set_axis(labels), dataset.upper(), dest / f"{dataset}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("manifest", type=Path, nargs="+")
    args = parser.parse_args()
    collect(args.manifest, args.dest)
