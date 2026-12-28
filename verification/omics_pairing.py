"""对冻结结果复核样本设计、支持蛋白和按板配对的双侧检验。"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits

from metrics.scoring import repeat_cv
from models.pacs.joint_design import sample_design


def exact_cv(a, b, plate):
    """枚举所有板交换的互补对，每对仅计算一次绝对差。"""
    ids = pd.factorize(plate)[0]
    n = int(ids.max()) + 1
    assert 1 < n <= 16 and ids.min() == 0
    a, b = a / a.mean(0), b / b.mean(0)
    delta, sq_delta = b - a, b*b - a*a

    def median_cv(total, square):
        """由线性强度的和与平方和求样本变异系数。"""
        var = np.maximum(square - total**2 / len(a), 0) / (len(a)-1)
        return np.median(np.sqrt(var) * len(a) / total, axis=1)

    size = 2**(n-1)
    hits = 0
    for i in range(0, size, 128):
        index = np.arange(i, min(size, i+128))[:, None]
        swap = ((index >> ids) & 1).astype(float)
        d, s = swap @ delta, swap @ sq_delta
        diff = np.abs(median_cv(a.sum(0)+d, (a*a).sum(0)+s)
                      - median_cv(b.sum(0)-d, (b*b).sum(0)-s))
        if i == 0:
            threshold = diff[0] - 1e-12
        hits += (diff >= threshold).sum()
    return hits / size


def check(output=Path("output"), dest=Path("report/audit/omicsGMF")):
    """核对两条流程的实际支持集合与基础设计空间，重算配对检验。"""
    tests = pd.read_csv(dest / "tests.csv")
    assert len(tests) == 24
    for dataset, rows in tests.groupby("dataset"):
        run = output / "validation" / dataset / "20261226_143920_213338"
        meta = pd.read_csv(run / "data/metadata.csv", index_col=0)
        x = pd.read_csv(run / "omicsGMF/omicsGMF/design.csv", index_col=0)
        assert x.index.equals(meta.index)
        design, _ = sample_design(meta.drop(columns="biological_group") if dataset == "sc" else meta)
        assert np.linalg.matrix_rank(np.c_[x, design]) == x.shape[1] == design.shape[1]+1
        keep = pd.read_csv(run / "omicsGMF/omicsGMF/support.csv", index_col=0).keep
        fit = pd.read_csv(run / "PACS3/pacs/fit/primary/penalties.csv", index_col=0)
        assert fit.index.equals(keep[keep].index)
        qc = meta.role.eq("calibration")
        values = {}
        for method in ("Raw", "PACS3", "omicsGMF"):
            file = "data/protein.csv" if method == "Raw" else f"{method}/corrected.csv"
            frame = pd.read_csv(run / file, index_col=0)
            assert frame.index.equals(meta.index) and frame.columns.equals(keep.index)
            values[method] = np.exp2(frame.loc[qc].dropna(axis=1).to_numpy())
            repeats = repeat_cv(frame, meta)
            if len(repeats):
                repeats.to_csv(dest / f"{dataset}_{method}_repeat.csv", index=False)
                print(dataset, method, len(repeats), repeats.cv_pct.median())
        masks = pd.read_csv(dest / f"{dataset}_masks.csv")
        for i, row in rows.iterrows():
            if row.unit == "plate":
                with threadpool_limits(limits=1):
                    p = exact_cv(values[row.method], values[row.reference], meta.loc[qc, "plate"])
            else:
                paired = masks[masks.weight == row.mnar_weight].pivot(index="case", columns="method", values="mae")
                delta = (paired[row.method] - paired[row.reference]).to_numpy()
                assert len(delta) == 10
                signs = 1 - 2*((np.arange(1024)[:, None] >> np.arange(10)) & 1)
                p = np.mean(np.abs(signs @ delta) >= abs(delta.sum()) - 1e-10)
            if row.n <= 12:
                np.testing.assert_allclose(row.p, p)
            tests.loc[i, "exact_p"] = p
        print(dataset, x.shape, len(fit), flush=True)
    tests["exact_q_all_24"] = false_discovery_control(tests.exact_p.to_numpy(), method="bh")
    tests.to_csv(dest / "exact.csv", index=False)
