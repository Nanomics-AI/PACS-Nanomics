"""在相同 QC 蛋白上分解板间方差，区分归一化与板校正带来的变化。"""
from pathlib import Path

import numpy as np
import pandas as pd

from metrics.scoring import linear_cv_pct


def decompose(run):
    """验证扣除方向，用各板 QC 的 log2 平均值量化偏移与实测变化的一致性。"""
    def read(name):
        """读取带样本索引的冻结表。"""
        return pd.read_csv(run / name, index_col=0)

    meta = read("data/metadata.csv")
    raw = read("data/protein.csv")
    norm = read("omicsGMF/normalized.csv")
    corrected = read("omicsGMF/corrected.csv")
    offsets = read("omicsGMF/omicsGMF/technical_offsets.csv")
    for frame in (raw, norm, corrected, offsets):
        assert frame.index.equals(meta.index) and frame.columns.equals(raw.columns)
    med = raw.median(axis=1)
    np.testing.assert_allclose(raw.sub(med-med.median(), axis=0), norm, atol=1e-8, rtol=0)
    np.testing.assert_allclose(norm - offsets, corrected, atol=1e-8, rtol=0)
    qc = meta.role.eq("calibration")
    keep = read("omicsGMF/omicsGMF/support.csv").keep
    cols = raw.columns[raw.loc[qc].notna().all() & keep]
    x, y, z = [frame.loc[qc, cols] for frame in (norm, offsets, corrected)]
    plate = meta.loc[qc, "plate"]
    x_bar, y_bar, z_bar = [frame.groupby(plate).mean() for frame in (x, y, z)]
    cov = ((x_bar-x_bar.mean())*(y_bar-y_bar.mean())).sum() / (len(x_bar)-1)
    change = y_bar.var() - 2*cov
    np.testing.assert_allclose(z_bar.var()-x_bar.var(), change, atol=1e-10)
    return dict(dataset=run.parent.name, n=len(cols), norm_plate_sd=x_bar.std().median(),
                offset_plate_sd=y_bar.std().median(), corrected_plate_sd=z_bar.std().median(),
                fraction_plate_var_up=(change > 1e-10).mean(),
                fraction_cv_up=(linear_cv_pct(z) > linear_cv_pct(x)+1e-10).mean())


def review(output=Path("output"), dest=Path("report/audit/omicsGMF")):
    """汇总已完成的全部对照，不挑选有利的配置。"""
    runs = sorted((output / "validation").glob("*/20261226_143920_213338"))
    assert len(runs) == 3
    pd.DataFrame([decompose(run) for run in runs]).to_csv(dest / "offsets.csv", index=False)
    rows = pd.concat(pd.read_csv(path) for path in sorted((dest / "sensitivity").glob("*.csv")))
    table = rows.pivot(index="dataset", columns="arm", values="median_qc_cv_pct")
    assert set(table.index) == {run.parent.name for run in runs}
    assert set(table.columns) == {"baseline", "rank1", "rank3", "long", "plate_only"}
    assert np.isfinite(table.to_numpy()).all()
    baseline = pd.read_csv(dest / "observed.csv").query("model == 'omicsGMF'").set_index("dataset")
    np.testing.assert_allclose(table.baseline, baseline.loc[table.index, "all_cv_pct"])
    table.to_csv(dest / "sensitivity.csv")
