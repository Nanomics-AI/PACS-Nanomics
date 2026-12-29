"""验证模拟续跑时 omicsGMF 沿用实验快照中的肽段协变量设置。"""
from unittest.mock import patch

import pandas as pd
import pytest

from simulation.paired import fit_reference


@pytest.mark.parametrize("enabled", [True, False])
def test_reference_features(tmp_path, enabled):
    """验证首次拟合传参，并拒绝复用协变量开关不同的结果。"""
    y = pd.DataFrame([[1., 2.]], index=["s"], columns=["a", "b"])
    features = pd.DataFrame({"length": [10, 12]}, index=y.columns)
    switches = {"omicsGMF": enabled}
    cfg = {"options": {"rank": "auto", "seed": 12007, "feature_covariates": switches}}

    def fit(matrix, meta, work, seed, rank, impute, *, features):
        work.mkdir(parents=True)
        if features is not None:
            features.to_csv(work / "feature_covariates.csv")

    with patch("simulation.paired.inputs", return_value=(y, None, None, features, cfg)), \
         patch("simulation.paired.read_mask", return_value=y * 0), \
         patch("simulation.paired.adapter.run", side_effect=fit) as run:
        fit_reference(tmp_path, "mask_1_1")
        assert run.call_args.kwargs["features"] is (features if enabled else None)
        fit_reference(tmp_path, "mask_1_1")
        run.assert_called_once()
        switches["omicsGMF"] = not enabled
        with pytest.raises(ValueError, match="协变量设置"):
            fit_reference(tmp_path, "mask_1_1")
