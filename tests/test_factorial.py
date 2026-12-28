"""验证两因素消融没有把岭惩罚、重复次数或插补后处理混入主效应。"""

import numpy as np
import pandas as pd
import pytest

from simulation.factorial import ARMS
from metrics.factorial import acceptance, contrasts
from models.pacs.algorithm import fit
from models.stages import parse_steps
from test_pacs_core import fixture


@pytest.mark.parametrize("repeats", [0, 4])
def test_independent_factors(repeats):
    """特征决定初始归一化，QC 权重只作用于联合拟合，岭惩罚固定。"""
    y, m, h = fixture(repeats, 35)
    data = {}
    expected = {
        "Base": ("normalization-only", "fixed"),
        "Features": ("helps-adaptive", "fixed"),
        "Weight": ("normalization-only", "adaptive"),
        "Both": ("helps-adaptive", "adaptive"),
    }
    assert ARMS == expected
    for arm, (method, policy) in ARMS.items():
        steps = dict(normalize=method, correct="joint-normalization", qc_policy=policy, impute="conditional")
        assert parse_steps(steps) == (method, "joint-normalization", "conditional")
        assert steps["qc_policy"] == policy
        diagnostics = {}
        corrected, filled, normalized = fit(y, m, h.T, impute=True, variant=method, qc_policy=policy,
                                            conditional=True, diagnostics=diagnostics)
        data[arm] = normalized
        pen = diagnostics["penalties"]
        assert pen.delta_ridge.eq(32).all()
        assert pen.qc_weight.eq(16).all() if policy == "fixed" else pen.qc_weight.lt(16).all()
        np.testing.assert_allclose(corrected + diagnostics["technical_offsets"], y)
        assert len(filled) == m.role.eq("study").sum()
    pd.testing.assert_frame_equal(data["Base"], data["Weight"])
    pd.testing.assert_frame_equal(data["Features"], data["Both"])


def test_factorial_contrasts():
    """主效应在另一因素的两个水平上等权取均值。"""
    scores = pd.DataFrame([dict(Base=10, Features=8, Weight=7, Both=4)])
    row = contrasts(scores).iloc[0]
    assert (row.features_main, row.weight_main, row.interaction) == (-2.5, -3.5, -1)


def test_votes():
    """真实指标需同时胜过两个参照；重复结果汇总后只计一票，平局和缺项不送分。"""
    real = pd.DataFrame({k: [.2, -.1, np.nan] for k in ARMS}, index=["asw", "plate_asw", "study"])
    real["Raw"] = [.25, .2, np.nan]
    real["omicsGMF"] = [.15, -.3, np.nan]
    sim = pd.DataFrame([{**dict.fromkeys(ARMS, .4), "omicsGMF": .4}],
                       index=pd.MultiIndex.from_tuples([(1., "mae_common")]))
    scores = acceptance(real, sim)
    assert scores.loc[scores.model.eq("Both"), "win"].tolist() == [False, True, False]
