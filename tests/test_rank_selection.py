"""验证自动选秩与历史固定秩复现的边界。"""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from metrics.rank_selection import rank_scores, pacs_scores
from models.pacs.rank_selection import choose_rank, refit_rank
from models.pacs.joint_design import JointConvergenceError
from models.presets import experiment_options
from pipeline.cli import parse_args


def test_auto_is_default_and_fixed_is_explicit():
    """默认独立选秩，命令行仍可复现原始参数。"""
    assert experiment_options()["rank"] == "auto"
    assert parse_args(["--rank", "auto"]).rank == "auto"
    assert parse_args(["--rank", "2"]).rank == 2


def test_inner_validation_uses_only_visible_study():
    """外层缺失始终不可见，QC 不变，候选秩共用两次拆分。"""
    meta = pd.DataFrame({"role": ["calibration"] * 6 + ["study"] * 18,
                         "plate": ["a", "b"] * 12})
    y = pd.DataFrame(np.ones((24, 30)))
    y.iloc[9, 1] = np.nan
    seen = []

    def predict(train, rank):
        """用可控预测检验选秩与平分处理。"""
        assert np.isnan(train.iloc[9, 1])
        pd.testing.assert_frame_equal(train.iloc[:6], y.iloc[:6])
        seen.append(train.isna())
        return train.fillna(1 if rank in (4, 8) else 0)

    scores = choose_rank(y, meta, 12007, predict)
    chosen = refit_rank(scores, lambda rank: rank)
    assert chosen == 4
    assert scores.selected.sum() == 1
    assert len(seen) == 8
    for j, mask in enumerate(seen):
        assert mask.equals(seen[j % 2])
        assert mask.sum().sum() > 1


def test_native_gmf_scores():
    """按折平均，不能挑选某一次恰好最低的验证误差。"""
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder / "omicsGMF").mkdir()
        path = folder / "omicsGMF/rank_selection.csv"
        cv = pd.DataFrame(dict(ncomp=[1, 1, 2, 2], mse=[1, 7, 3, 3], selected=[False, False, True, True]))
        cv.to_csv(path, index=False)
        result = rank_scores(folder, "omicsGMF")
        assert result.loc[result.selected, "rank"].item() == 2
        cv.assign(selected=~cv.selected).to_csv(path, index=False)
        with pytest.raises(ValueError, match="验证误差"):
            rank_scores(folder, "omicsGMF")


def test_refit_requires_convergence():
    """首选秩未收敛时记录失败，仅允许已收敛候选参与选择。"""
    scores = pd.DataFrame(dict(rank=[1, 2, 4], mean_rmse=[3., 2., 1.], failure=[""] * 3))

    def refit(rank):
        """模拟内部验证成功但全量达到迭代上限。"""
        if rank == 4:
            raise JointConvergenceError("达到迭代上限")
        return rank

    assert refit_rank(scores, refit) == 2
    assert "迭代上限" in scores.loc[2, "failure"]
    serialized = scores.to_records(index=False, column_dtypes={"failure": "U512"})
    assert not serialized.dtype.hasobject
    result = pacs_scores(pd.DataFrame.from_records(serialized))
    assert result.loc[result.selected, "rank"].item() == 2
    with pytest.raises(JointConvergenceError, match="没有可收敛"):
        refit_rank(scores.iloc[[2]].copy(), refit)
    with pytest.raises(ValueError, match="数据错误"):
        refit_rank(scores, lambda rank: int("数据错误"))
