"""按材料、板号及掩码复核研究模型和统计比较。"""
import numpy as np
import pandas as pd
import pytest

from metrics.paired_significance import paired_test, adjust_tests
from models.pacs.separation import plate_component
from models.pacs.detection import adjust
from models.pacs.algorithm import fit
from test_pacs_core import fixture


def test_plate_component():
    """分解不改变组均值，残余投影能量满足预定收缩公式。"""
    meta = pd.DataFrame(dict(role=["study"] * 8, material_id=range(8),
                             biological_group=list("AAAABBBB"), plate=list("11221212")))
    signal = pd.get_dummies(meta.plate, dtype=float).add(np.arange(8), axis=0)
    delta, stats = plate_component(signal, meta)
    np.testing.assert_allclose(delta.groupby(meta.biological_group).mean(), 0., atol=1e-12)
    assert stats["after"] == pytest.approx(stats["before"] * (1 - stats["fraction"])**2)
    assert 0 < stats["after"] < stats["before"]
    with pytest.raises(ValueError, match="混杂"):
        plate_component(signal, meta.assign(plate=meta.biological_group))
    with pytest.raises(ValueError, match="重复"):
        plate_component(signal, meta.assign(material_id=1))


def test_missingness_floor():
    """随机漏检下限只收缩修正幅度，保留所有原观测。"""
    rng = np.random.default_rng(887)
    mu = pd.DataFrame(np.tile(np.linspace(8, 16, 80), (40, 1)))
    y = mu + rng.normal(0, .4, mu.shape)
    y = y.mask((y + rng.normal(size=y.shape) < 10) | (rng.random(size=y.shape) < .15))
    study = np.ones(len(mu), dtype=bool)
    old = adjust(y, mu, 0 * mu, study)
    current = adjust(y, mu, 0 * mu, study, temper=True)
    assert (current >= old).all().all() and (current <= mu).all().all()
    assert (current > old).any().any()
    pd.testing.assert_frame_equal(current.where(y.notna()), mu.where(y.notna()))


def test_block_significance():
    """同一板多个进样只能交换一次，退步方向的显著差异不算改善。"""
    a, b = np.zeros(10), np.ones(10)
    assert paired_test(a, b, "mae_common")["p"] == pytest.approx(2/1024)
    assert paired_test(a, b, "mae_common", np.repeat([0, 1], 5))["p"] == .5
    assert paired_test(-a, -b, "plate_asw")["improvement"] == 1
    assert paired_test(a, a, "asw")["p"] == 1
    frame = adjust_tests(pd.DataFrame({"p": [.0001, .002, .035, .5], "improvement": [1., -2., 1., 1.]}))
    assert frame.stars.tolist() == ["***", "**", "*", "ns"]
    assert frame.significant_gain.tolist() == [True, False, True, False]


@pytest.mark.parametrize("policy", ["pooled", "fixed"])
def test_research_prediction(policy):
    """分解板效应和检出率只改变技术归属，不改变联合模型的仪器尺度预测。"""
    y, m, h = fixture(0, 42)
    options = dict(impute=True, variant="helps-adaptive", qc_policy=policy)
    old, new = {}, {}
    corr0, _, _ = fit(y, m, h, diagnostics=old, **options)
    corr, filled, _ = fit(y, m, h, diagnostics=new, research=True, adjust_coverage=True, **options)
    np.testing.assert_allclose(corr + new["technical_offsets"], y, atol=1e-10)
    np.testing.assert_allclose(corr0 + old["technical_offsets"], y, atol=1e-10)
    assert new["penalties"].delta_ridge.eq(32).all()
    if policy == "pooled":
        assert new["penalties"].qc_weight.between(1., 16., inclusive="neither").all()
    assert new["separation"].after.iloc[0] <= new["separation"].before.iloc[0]
    assert filled.notna().all().all()
