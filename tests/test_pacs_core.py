"""验证 PACS 单次与重复测量共享的校正路径。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models.baseline_normalization import normalize
from models.pacs.adapter import run
from models.pacs.algorithm import fit, fit_sam
from models.pacs.routine_qc_calibration import fit_response
from models.pacs.prediction import repeat_proxy
from models.stages import execute


def fixture(repeats=0, proteins=14):
    """生成同一 QC 池和带独立生物基线的 Study。"""
    rng = np.random.default_rng(7)
    n = 21 + 2 * repeats
    idx = pd.Index([f"r{i}" for i in range(n)], name="run_id")
    materials = ["QC"] * 12 + [f"s{i}" for i in range(9)] + [f"m{i // 2}" for i in range(2 * repeats)]
    meta = pd.DataFrame({
        "material_id": materials,
        "role": ["calibration"] * 12 + ["study"] * (n - 12),
        "plate": ["AB"[i % 2] for i in range(n)],
        "biological_group": ["control"] * n,
    }, index=idx)
    drift = rng.uniform(-0.8, 0.8, n)
    drift[:12] = np.linspace(-1, 1, 12)
    h = pd.DataFrame({"HELP": 12 + drift}, index=idx)
    bio = rng.normal(15, 1, (10 + repeats, proteins))
    values = bio[pd.factorize(np.array(materials))[0]] + drift[:, None] + rng.normal(0, 0.05, (n, proteins))
    y = pd.DataFrame(values, index=idx, columns=[f"p{i}" for i in range(proteins)])
    y.iloc[13, 0] = np.nan
    return y, meta, h


class PacsCoreTests(unittest.TestCase):
    def test_normalization_is_stable_across_modes(self):
        """分别运行三个真实入口，检查下游拟合不会改写上游结果。"""
        with tempfile.TemporaryDirectory() as folder:
            for repeats in (0, 9):
                with self.subTest(repeats=repeats):
                    tables = (*fixture(repeats, 42), None)
                    steps = ["normalization-only", "joint-normalization", "joint-imputation"]
                    results = []
                    for count in range(1, 4):
                        path = Path(folder) / f"{repeats}_{count}"
                        pipeline = steps[:count] + [None] * (3 - count)
                        results.append(dict(execute(tables, pipeline, {"seed": 183}, path)))
                    basic, joint, full = results
                    for result in (joint, full):
                        np.testing.assert_allclose(basic["normalized"], result["normalized"],
                                                   rtol=0, atol=1e-12)
                    np.testing.assert_allclose(joint["corrected"], full["corrected"],
                                               rtol=0, atol=1e-12)
                    observed = tables[0].notna()
                    np.testing.assert_allclose(full["imputed"].where(observed), full["corrected"],
                                               rtol=0, atol=1e-12)

    def test_fixed_singleton_preserves_baseline(self):
        y, m, h = fixture()
        before, _, _ = fit(y, m, h, basic=True)
        changed = y.copy()
        changed.iloc[12] += 5
        after, _, _ = fit(changed, m, h.iloc[::-1], basic=True)
        np.testing.assert_allclose(after.iloc[12] - before.iloc[12], 5)
        self.assertGreater(abs(before.iloc[12] - y.iloc[12]).max(), 0.01)
        h.iloc[12] = 100
        outside, _, _ = fit(y, m, h, basic=True)
        np.testing.assert_allclose(outside.iloc[12], y.iloc[12])

    def test_no_correction_and_insufficient_qc(self):
        y, m, h = fixture()
        m["spike_log2"] = 0.0
        offset, _ = fit_response(y, h, m, m.role.eq("calibration").to_numpy(), "No correction")
        np.testing.assert_array_equal(offset, 0)
        with self.assertRaisesRegex(ValueError, "QC"):
            fit(y.iloc[12:], m.iloc[12:], h.iloc[12:])

    def test_mixed_materials(self):
        y, m, h = fixture(9, 42)
        adjusted, filled, baseline = fit(y, m, h, impute=True)
        study = m.role.eq("study")
        self.assertTrue(adjusted.isna().equals(y.isna()))
        self.assertTrue(baseline.isna().equals(y.isna()))
        _, original, _ = fit_sam(y, m, h, impute=True)
        # 原版 2.6.6rc1 在同一合成输入上的单次插补值和重复材料校正值。
        self.assertAlmostEqual(original.loc["r13", "p0"], 14.837708633326148, places=5)
        self.assertAlmostEqual(original.loc["r21", "p0"], 14.850765152530839, places=5)
        np.testing.assert_allclose(filled.where(y.loc[study].notna()), adjusted.loc[study])
        proxy = repeat_proxy(y.loc[study], (y - adjusted).loc[study], m.loc[study])
        self.assertTrue(np.isnan(proxy[:9]).all())
        self.assertTrue(np.isfinite(proxy[9:]).all())

    def test_helps_axes_and_plate_independence(self):
        y, meta, h = fixture()
        expected, _, _ = fit(y, meta, h, basic=True)
        changed = meta.assign(plate=meta.index, biological_group="new")
        actual, _, _ = fit(y, changed, h.T.iloc[:, ::-1], basic=True)
        pd.testing.assert_frame_equal(expected, actual)
        minimal, _, _ = fit(y, meta[["role", "material_id"]], h.T, basic=True)
        pd.testing.assert_frame_equal(expected, minimal)
        with self.assertRaisesRegex(ValueError, "HELPS"):
            fit(y, meta, h.T.iloc[:, :-1], basic=True)

    def test_joint_offsets_and_protected_group(self):
        y, meta, h = fixture()
        meta.loc[meta.role.eq("calibration"), "biological_group"] = "QC"
        meta.loc[meta.index[12:16], "biological_group"] = "case"
        y.loc[meta.biological_group.eq("case")] += 3
        y.loc[meta.plate.eq("B")] += 0.8
        details = {}
        result, filled, baseline = fit(y, meta, h.T, impute=True, diagnostics=details)
        self.assertGreater(details["delta_beta"].abs().max().max(), 1e-4)
        self.assertGreater(details["plate_offsets"].abs().max().max(), 0.1)
        np.testing.assert_allclose(details["plate_offsets"].mean(), 0, atol=1e-12)
        np.testing.assert_allclose(result, baseline - details["plate_offsets"] - details["help_increment"])
        np.testing.assert_allclose(result + details["technical_offsets"], y)
        groups = result.groupby(meta.biological_group).mean()
        self.assertGreater((groups.loc["case"] - groups.loc["control"]).mean(), 2)
        self.assertTrue(np.isfinite(filled.loc["r13", "p0"]))
        with self.assertRaisesRegex(ValueError, "混杂"):
            fit(y, meta.assign(biological_group=meta.plate), h)

    def test_traditional_methods_preserve_missingness(self):
        y = pd.DataFrame([[2., 4., 6.], [1., 3., 5.], [3., np.nan, 3.]])
        for method in ("center-mean", "center-median", "quantile"):
            result = normalize(y, method)
            self.assertTrue(result.isna().equals(y.isna()))
            self.assertEqual(result.iloc[2, 0], result.iloc[2, 2])
            np.testing.assert_allclose(result.iloc[0], result.iloc[1])

    def test_adapter_singletons(self):
        y, m, h = fixture()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "pacs"
            normalized, prediction = run(y, m, h, None, out, 183, True)
            self.assertEqual(set(p.name for p in (out / "fit/primary").iterdir()),
                             {"normalized_observed.csv", "fixed_T0_normalized.csv", "study_imputed.csv", "rank_selection.csv",
                              "design.csv", "support.csv", "technical_offsets.csv", "coefficients.csv",
                              "fixed_T0_offsets.csv", "delta_beta.csv", "plate_offsets.csv", "help_increment.csv"})
            scores = pd.read_csv(out / "fit/primary/rank_selection.csv")
            self.assertEqual(scores.loc[scores.selected, "rank"].item(), scores.loc[scores.mean_rmse.idxmin(), "rank"])
            self.assertTrue(normalized.attrs["normalization_only_path"].exists())
            self.assertTrue(normalized.isna().equals(y.isna()))
            self.assertTrue(np.isfinite(prediction.iloc[1, 0]))

