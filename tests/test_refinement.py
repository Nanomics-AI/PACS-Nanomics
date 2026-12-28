"""核对筛选边界和单次测量的检出率校正。"""

import numpy as np
import pandas as pd
import pytest

from data.filter import screen_proteins
from main import analysis_meta
from models.pacs.coverage import coverage_offset
from models.stages import execute
from test_pacs_core import fixture


def test_detection_filter():
    """组内达标即可，未知分组按整体比例，QC 不进入分母。"""
    m = pd.DataFrame(dict(role=["calibration"] + ["study"] * 4,
                          biological_group=["qc", "a", "a", "b", "b"]))
    y = pd.DataFrame([[5, 1, np.nan, np.nan, np.nan], [5, 1, np.nan, 1, np.nan]])
    assert screen_proteins(y, m, 1, .5, True).kept.tolist() == [True, True]
    assert screen_proteins(y, m, 1, .5, False).kept.tolist() == [False, True]
    assert screen_proteins(y, m, 2, 0, True).kept.tolist() == [False, True]
    with pytest.raises(ValueError):
        screen_proteins(y, m, 1, 1.1, True)


@pytest.mark.parametrize("repeated", [True, False])
def test_refined_pipeline(tmp_path, repeated):
    """实际运行适配器并核对测量设计、组均值、缺失位及原始尺度。"""
    steps = dict(normalize="helps-adaptive", correct="joint-normalization",
                 qc_policy="adaptive", impute="conditional")
    options = dict(seed=12007, rank=2, pipelines={"Refined": steps})
    y, metadata, h = fixture(4 if repeated else 0, 35)
    m = analysis_meta(metadata, {"repeat": repeated})
    study = m.role.eq("study")
    y.iloc[14, :7] = np.nan
    prior, refined = [], []
    for active, results in [(False, prior), (True, refined)]:
        folder = tmp_path / str(active)
        config = dict(options, single_coverage=active)
        matrices = dict(execute((y, m, h, None), config["pipelines"]["Refined"], config, folder))
        offsets = pd.read_csv(folder / "pacs/fit/primary/technical_offsets.csv", index_col=0)
        results.extend([matrices["corrected"], matrices["imputed"] + offsets])
    np.testing.assert_allclose(prior[1], refined[1], atol=1e-8)
    pd.testing.assert_frame_equal(prior[0].loc[~study], refined[0].loc[~study])
    if repeated:
        pd.testing.assert_frame_equal(prior[0], refined[0])
    else:
        assert not prior[0].equals(refined[0])
        np.testing.assert_allclose(prior[0].loc[study].mean(), refined[0].loc[study].mean(), atol=1e-10)
        assert coverage_offset(y.loc[study].fillna(1), m.loc[study]).eq(0).all().all()
