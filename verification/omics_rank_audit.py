"""核对两次独立自动选秩的常规运行，对比已冻结的固定秩基线。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from metrics.rank_selection import rank_scores
from metrics.scoring import linear_cv_pct, repeat_cv, structure
from verification.omics_pairing import exact_cv
from threadpoolctl import threadpool_limits


def compare(pacs_id, gmf_id, output=Path("output"), dest=Path("report/audit/omicsGMF"), *, pacs_reruns=None):
    """逐字节核对四张输入表，在相同蛋白上按板穷举方法交换。"""
    tables, scores, pairs = [], [], []
    base = pd.read_csv(dest / "observed.csv")
    for dataset in base.dataset.unique():
        runs = {"PACS3": (pacs_reruns or {}).get(dataset, pacs_id), "omicsGMF": gmf_id}
        old = output / "validation" / dataset / "20261226_143920_213338"
        raw = pd.read_csv(old / "data/protein.csv", index_col=0)
        meta = pd.read_csv(old / "data/metadata.csv", index_col=0)
        cfg = json.loads((old / "config.json").read_text(encoding="utf8"))
        qc = meta.role.eq("calibration")
        complete = raw.loc[qc].notna().all()
        frames = {"Raw": raw}
        ranks = {}
        for name, run_id in runs.items():
            run = output / "rank_audit" / dataset / run_id
            snapshot = json.loads((run / "config.json").read_text(encoding="utf8"))
            assert snapshot["data"] == cfg["data"]
            options = snapshot["options"]
            assert options["rank"] == "auto" and options["seed"] == cfg["options"]["seed"]
            assert options["pipelines"][name] == cfg["options"]["pipelines"][name]
            for key in ("metadata", "protein", "features", "help"):
                file = f"data/{key}.csv"
                assert (old / file).read_bytes() == (run / file).read_bytes(), file
            native = rank_scores(run / name, name)
            scores.append(native.assign(dataset=dataset, run_id=run_id))
            ranks[name] = native.loc[native.selected, "rank"].item()
            matrix = pd.read_csv(run / name / "corrected.csv", index_col=0)
            assert matrix.isna().equals(raw.isna())
            if ranks[name] == 2:
                historical = pd.read_csv(old / name / "corrected.csv", index_col=0)
                np.testing.assert_allclose(matrix, historical, atol=1e-8, rtol=0)
            frames[name] = matrix
        summary = structure(frames, meta, cfg["data"]["has_biogrp"]).set_index("model")
        linear = {}
        for name, matrix in frames.items():
            block = matrix.loc[qc, complete]
            linear[name] = np.exp2(block.to_numpy())
            tables.append(dict(dataset=dataset, method=name, rank=ranks.get(name), qc_n=block.shape[1],
                               qc_cv=linear_cv_pct(block).median()/100,
                               repeat_cv=repeat_cv(matrix, meta).cv_pct.median()/100,
                               group_asw=summary.loc[name, "asw"], plate_asw=summary.loc[name, "plate_asw"]))
        with threadpool_limits(limits=1):
            p = exact_cv(linear["PACS3"], linear["omicsGMF"], meta.loc[qc, "plate"])
        pairs.append(dict(dataset=dataset, plates=meta.plate.nunique(), exact_p=p))
    results = pd.DataFrame(tables)
    tests = pd.DataFrame(pairs)
    tests["bh_q_three"] = false_discovery_control(tests.exact_p.to_numpy())
    results.to_csv(dest / "auto_observed.csv", index=False)
    tests.to_csv(dest / "auto_tests.csv", index=False)
    pd.concat(scores).to_csv(dest / "auto_scores.csv", index=False)
    print(results.round(5).to_string(index=False))
    print(tests.to_string(index=False))
