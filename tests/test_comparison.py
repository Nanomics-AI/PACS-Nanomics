"""核对配对遮蔽的方向、共同预测范围与汇总顺序。"""
import unittest

import numpy as np
import pandas as pd

from metrics.scoring import errors
from metrics.scoring import prediction_bias
from reporting.integrated import paired_results


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.truth = pd.DataFrame([[2., 3., 4., 5.]])
        self.mask = pd.DataFrame([[1, 2, 2, 0]])
        self.models = {"PACS": pd.DataFrame([[2., 5., 6., 5.]]),
                       "omicsGMF": pd.DataFrame([[3., 3., np.nan, 5.]])}

    def test_bias_is_paired_and_signed(self):
        bias = pd.DataFrame(prediction_bias(self.truth, self.mask, self.models))
        cells = bias.set_index(["model", "mechanism"])
        self.assertEqual(cells.loc[("PACS", "MNAR"), "common_n"], 1)
        self.assertEqual(cells.loc[("PACS", "MNAR"), "mean_error"], 2.)
        self.assertEqual(cells.loc[("omicsGMF", "MNAR"), "overestimate_fraction"], 0.)
        self.assertEqual(cells.loc[("omicsGMF", "MCAR"), "mean_error"], 1.)

    def test_aggregation_matches_by_case(self):
        first = errors(self.truth, self.mask, self.models)
        second = first.replace({"model": {"PACS": "omicsGMF", "omicsGMF": "PACS"}})
        data = pd.concat([first.assign(case="a", repeat=1), second.assign(case="b", repeat=2)])
        data["mnar_weight"] = .5
        widths = data.loc[data.mechanism.eq("ALL"), ["case", "model", "repeat", "mnar_weight"]]
        widths = widths.assign(common_proteins=3, asw=np.nan, plate_asw=.25)
        masks = widths.drop(columns=["model"]).drop_duplicates().assign(
            mcar_count=1, mnar_count=2, actual_rate=.1)
        cases, stats = paired_results(data.iloc[::-1], widths, masks)
        self.assertEqual(stats.loc[.5, "wins"], 1)
        self.assertAlmostEqual(stats.loc[.5, "delta_mae_common"], 0.)
        self.assertAlmostEqual(stats.loc[.5, "mnar_fraction"], 2 / 3)
        self.assertTrue(cases.PACS_asw.isna().all())
        with self.assertRaises(ValueError):
            paired_results(data, widths.iloc[1:], masks)
