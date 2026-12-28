"""研究版 HELPS 的校准边界、数据隔离与插补回归测试。"""
import numpy as np
import pandas as pd
import pytest

from models.pacs.algorithm import fit
from models.pacs.detection import adjust
from models.stages import parse_steps
from test_pacs_core import fixture


@pytest.mark.parametrize("repeats", [0, 4])
def test_calibration_isolation(repeats):
    """改变 Study 蛋白、板号和分组不会影响初始技术偏移。"""
    y, m, h = fixture(repeats, 35)
    rng = np.random.default_rng(18)
    h = pd.concat([h.HELP + k + rng.normal(0, .05, len(y)) for k in range(8)], axis=1)
    h.columns = [f"h{k}" for k in range(8)]
    h.iloc[-1] += 20
    diag = {}
    baseline = fit(y, m, h.T, basic=True, variant="helps-adaptive", diagnostics=diag)[0]
    shifted = y.copy()
    shifted.loc[m.role.eq("study")] += 5
    altered = fit(shifted, m.assign(plate="all", biological_group="X"), h, basic=True,
                  variant="helps-adaptive")[0]
    np.testing.assert_allclose(y - baseline, shifted - altered, atol=1e-10)
    assert diag["help_support"].distance.iloc[-1] > 0
    assert np.abs((y - baseline).iloc[-1]).sum() > 0
    assert diag["help_weights"].weight.between(.25, 4).all()
    joint = {}
    corrected, filled, first = fit(y, m, h, impute=True, variant="helps-adaptive",
                                   conditional=True, diagnostics=joint)
    pd.testing.assert_frame_equal(first, baseline)
    np.testing.assert_allclose(corrected + joint["technical_offsets"], y, atol=1e-10)
    assert np.abs(joint["delta_beta"].to_numpy()).sum() > 0
    assert filled.index.equals(m.index[m.role.eq("study")])
    pd.testing.assert_frame_equal(filled.where(y.loc[filled.index].notna()), corrected.loc[filled.index])


def test_detection_only_changes_missing_study():
    """低丰度漏检时只下调可预测的 Study 缺失值。"""
    rng = np.random.default_rng(2)
    pred = pd.DataFrame(np.tile(np.linspace(8, 16, 60), (40, 1)))
    raw = pred + rng.normal(0, .4, pred.shape)
    raw = raw.mask(raw + rng.normal(size=pred.shape) < 11)
    study = np.arange(len(raw)) > 4
    diag = {}
    result = adjust(raw, pred, pred * 0, study, diag)
    changed = result.ne(pred)
    assert changed.any().any() and not changed.loc[~study].any().any()
    assert not (changed & raw.notna()).any().any()
    assert (result <= pred).all().all()
    assert diag["detection"].mean_shift.iloc[0] > 0


def test_conditional_requires_joint():
    """未拟合联合模型时不能单独请求检出概率修正。"""
    with pytest.raises(ValueError):
        parse_steps({"normalize": "helps-adaptive", "impute": "conditional"})


def test_plate_holdout_isolation(tmp_path):
    """改变整块测试板的蛋白量只改变该板观测，不改变为它估计的偏移。"""
    from metrics.plate_validation import validate_plates

    y, m, h = fixture()
    plate = m.plate.eq("A") & m.role.eq("calibration")
    validate_plates(y, m, h, ["helps-adaptive"], 2, tmp_path)
    path = tmp_path / "helps-adaptive_heldout.csv"
    original = pd.read_csv(path, index_col=0)
    changed = y.copy()
    changed.loc[plate] += 5
    validate_plates(changed, m, h.T, ["helps-adaptive"], 2, tmp_path)
    updated = pd.read_csv(path, index_col=0)
    np.testing.assert_allclose((updated - original).loc[m.index[plate]], 5.)
    assert len(pd.read_csv(tmp_path / "folds.csv")) == 2
