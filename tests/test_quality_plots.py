"""检查质量图的输入方向、日志及阶段调度。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from visualization.Box_plotting import plot_qa_box_int_and_number
from visualization.Completeness_plotting import plot_overall_completeness, plot_completeness_vs_abundance_scatter
from visualization.Correlation_plotting import plot_correlation_distribution
from visualization.CV_plotting import plot_cv_violin
from visualization.Distribution_plotting import plot_distribution, plot_distribution_hist
from visualization.Filter_plotting import plot_filter_mask
from visualization.Imputation_plotting import plot_imputation_vs_covariate, plot_decision_boundary_estimation_curve
from visualization.PCA_plotting import pca, plot_pca, plot_pca_metadata_vectors, plot_pca_metadata_eta2
from visualization.Scatter_plotting import plot_scatter_series
from metrics.scoring import get_cv_log, feature_correlations
from pipeline.stage import evaluate


class QualityPlotsTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        rng = np.random.default_rng(17)
        self.meta = pd.DataFrame({
            "role": ["calibration"] * 6 + ["study"] * 18,
            "plate": [1, 2] * 12,
            "order": np.arange(24),
            "biological_group": ["QC"] * 6 + ["A", "B"] * 9,
            "material_id": list(range(24)),
        }, index=[f"s{i}" for i in range(24)])
        means = np.linspace(8, 17, 100)
        data = rng.normal(means, .6, size=(24, 100))
        data[rng.uniform(size=data.shape) < np.linspace(.8, .01, 100)] = np.nan
        self.y = pd.DataFrame(data, index=self.meta.index)
        self.after = self.y.fillna(self.y.mean())

    def test_all_figures(self):
        y, meta = self.y, self.meta
        scores, _ = pca(y, meta)
        mask = y.isna().astype(int)
        cases = [
            (plot_qa_box_int_and_number, (y, meta), dict(processed=self.after)),
            (plot_filter_mask, (mask,), {}),
            (plot_cv_violin, (y, meta), dict(processed=self.after)),
            (plot_pca, (y, meta), dict(processed=self.after, show_ellipse=True)),
            (plot_pca_metadata_vectors, (scores, meta), {}),
            (plot_pca_metadata_eta2, (scores, meta), {}),
            (plot_distribution, (y, meta), dict(processed=self.after)),
            (plot_scatter_series, (y, meta, "order"), dict(processed=self.after, plot_linreg=True)),
            (plot_decision_boundary_estimation_curve, (y, meta), dict(plot_all_fits=True)),
            (plot_correlation_distribution, (y, meta, "order"), dict(processed=self.after)),
            (plot_distribution_hist, (y.mean(),), {}),
            (plot_completeness_vs_abundance_scatter, (y, meta), dict(processed=self.after)),
            (plot_overall_completeness, (y, meta), dict(processed=self.after)),
            (plot_imputation_vs_covariate, (y, meta, mask, "order"), {}),
        ]
        for func, args, kwargs in cases:
            with self.subTest(plot=func.__name__):
                path = self.folder / f"{func.__name__}.png"
                fig = func(*args, **kwargs, outfile=path)
                self.assertIsInstance(fig, Figure)
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        pd.testing.assert_frame_equal(mask, y.isna().astype(int))
        log = (self.folder / "Figure_log.txt").read_text(encoding="utf8")
        self.assertEqual(log.count("###CAPTION###"), len(cases))

    def test_metrics_and_axes(self):
        raw = self.y.iloc[:, 0].dropna()
        expected = np.sqrt(2 ** (raw.std() ** 2 * np.log(2)) - 1)
        self.assertAlmostEqual(get_cv_log(self.y)[0], expected)
        self.assertAlmostEqual(get_cv_log(raw), expected)
        self.assertAlmostEqual(feature_correlations(self.y, self.meta.order)[0],
                               self.y[0].corr(self.meta.order))
        with self.assertRaisesRegex(ValueError, "同序"):
            plot_pca(self.y, self.meta.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "同序"):
            plot_distribution(self.y, self.meta, processed=self.after.T)
        self.assertIsInstance(plot_pca(self.y, self.meta, color_by="Missingness"), Figure)
        self.assertFalse((self.folder / "Figure_log.txt").exists())

    def test_stage(self):
        dest = self.folder / "imputed"
        _, details = evaluate(self.after, self.meta, {"repeat": False}, self.y, dest,
                              before=self.y, plots=["cv", "pca"])
        self.assertEqual(details["figures"], ["cv.png", "pca.png"])
        for name in details["figures"]:
            self.assertTrue((dest / name).is_file())
        log = (dest / "Table_log.txt").read_text(encoding="utf8")
        self.assertIn("pca.csv", log)
        self.assertIn("differential.csv", log)
