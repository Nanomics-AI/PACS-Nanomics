"""遮蔽实验的机制、尺度、覆盖率和分组边界。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from metrics.scoring import errors, restore_scale, structure
from simulation.sim_imputation import read_mask, simulate


class ImputationTest(unittest.TestCase):
    def setUp(self):
        self.y = pd.DataFrame(np.random.default_rng(7).normal(13, 2, (9, 600)),
                              index=list("qabcdefgh"))
        self.meta = pd.DataFrame(dict(role=["calibration"] + ["study"] * 8,
                                      plate=[1] + [1, 2] * 4,
                                      biological_group=["QC"] + ["A"] * 4 + ["B"] * 4),
                                 index=self.y.index)
        self.y.iloc[1, 0] = np.nan
        self.spec = dict(seed=100, mistot=.1, mnar=[.25, .5, .75, 0, 1], repeats=2)

    def test_reference_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = simulate(self.y, self.meta, self.spec, root / "masks")
            self.assertEqual(len(table), 10)
            self.assertTrue(table.loc[table.mnar_weight == 0, "mnar_count"].eq(0).all())
            self.assertTrue(table.loc[table.mnar_weight == 1, "mcar_count"].eq(0).all())
            mask = read_mask(root / "masks", "mask_02_001", self.y, self.meta)
            self.assertFalse(mask.loc["q"].any())
            self.assertEqual(mask.iloc[1, 0], 0)
            self.assertLess(self.y.to_numpy()[mask == 2].mean(), self.y.to_numpy()[mask == 1].mean())
            with self.assertRaises(ValueError):
                read_mask(root / "masks", "mask_02_001", self.y.iloc[:, ::-1], self.meta)
            simulate(self.y, self.meta, dict(self.spec, mnar=[.25, .5, .75]), root / "paper")
            for key in ("mask_01_001", "mask_03_002"):
                a, b = [read_mask(root / folder, key, self.y, self.meta)
                        for folder in ("masks", "paper")]
                pd.testing.assert_frame_equal(a, b)

    def test_coverage_and_common_mae(self):
        y = pd.DataFrame([[1., 2., 3., np.nan]])
        mask = pd.DataFrame([[1, 1, 2, 0]])
        estimates = {"a": pd.DataFrame([[1., 6., 5., 500.]]),
                     "b": pd.DataFrame([[2., np.nan, 3., 800.]])}
        result = errors(y, mask, estimates).set_index(["model", "mechanism"])
        self.assertAlmostEqual(result.loc[("b", "ALL"), "coverage"], 2/3)
        self.assertEqual(result.loc[("a", "ALL"), "mae"], 2)
        self.assertEqual(result.loc[("a", "ALL"), "mae_common"], 1)
        self.assertEqual(result.loc[("b", "MCAR"), "mae_common"], 1)
        self.assertEqual(result.loc[("a", "MNAR"), "masked"], 1)

    def test_missing_predictions(self):
        y = pd.DataFrame([[1., 2.]])
        result = errors(y, pd.DataFrame([[1, 0]]), {"a": y * np.nan})
        self.assertEqual(result.loc[0, "coverage"], 0)
        self.assertTrue(pd.isna(result.loc[0, "mae"]))
        self.assertTrue(pd.isna(result.loc[2, "coverage"]))

    def test_offset_direction(self):
        offsets = pd.DataFrame(3., index=self.y.index, columns=self.y.columns)
        adjusted = self.y.fillna(12) - offsets
        raw = restore_scale(self.y, adjusted, offsets)
        self.assertEqual(raw.iloc[1, 0], 12)
        with self.assertRaises(ValueError):
            restore_scale(self.y, adjusted, -offsets)

    def test_asw_common_support_and_unknown_groups(self):
        other = self.y.copy()
        other.iloc[3, 1] = np.nan
        imputed = {"a": self.y, "b": other}
        known = structure(imputed, self.meta, True)
        self.assertTrue(known.common_proteins.eq(598).all())
        self.assertAlmostEqual(known.asw.iloc[0], known.asw.iloc[1])
        self.assertTrue(known.asw.between(-1, 1).all())
        unknown = structure(imputed, self.meta, False)
        self.assertTrue(unknown.asw.isna().all())
        self.assertTrue(unknown.plate_asw.between(-1, 1).all())
