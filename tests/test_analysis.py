"""检查分组语义、跨板重复、差异统计和磁盘复核。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from main import analysis_meta, run_dataset
from metrics.difference_analysis import compare_groups, differential
from visualization.volcano import volcano_plot
from metrics.scoring import summarize
from metrics.stage import evaluate
from reporting.benchmark import collect
from reporting.summary import generate
from verification.results import check


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.meta = pd.DataFrame({
            "role": ["calibration"] * 2 + ["study"] * 8,
            "plate": [1, 2] * 5,
            "material_id": ["pool"] * 2 + list("aabbccdd"),
            "biological_group": ["QC"] * 2 + list("AAAABBBB"),
        }, index=[f"s{i}" for i in range(10)])
        self.y = pd.DataFrame({"p": np.arange(10.), "q": np.arange(10.)[::-1]}, index=self.meta.index)

    def test_unknown_group_independent_from_repeat(self):
        self.meta["biological_group"] = self.meta.index
        cfg = {"has_biogrp": False, "repeat": True}
        meta = analysis_meta(self.meta, cfg)
        self.assertEqual(set(meta.biological_group), {"calibration", "study"})
        self.assertEqual(self.meta.biological_group.iloc[0], "s0")
        stats, details = evaluate(self.y, meta, cfg, self.y, self.root / "analysis")
        self.assertIn("diff_skip", details)
        self.assertEqual(stats["repeat_materials"], 4)
        self.assertFalse((self.root / "analysis/differential.csv").exists())

    def test_repeat_cv_is_linear_and_between_plates(self):
        info = summarize(self.y, self.meta)
        self.assertAlmostEqual(info["median_study_cv_pct"], 100 * np.sqrt(.5) / 1.5)
        self.meta["plate"] = 1
        self.assertIsNone(summarize(self.y, self.meta)["median_study_cv_pct"])

    def test_volcano_comparisons(self):
        """不同组对单独编号，图中保留基线和各方法的方向与计数。"""
        meta = self.meta.copy()
        meta.loc[meta.role == "study", "material_id"] = list("abcdefgh")
        meta.loc[meta.role == "study", "biological_group"] = list("AAABBBCC")
        compare_groups({"Raw": self.y, "PACS3": self.y + 1}, meta, self.root)
        summary = pd.read_csv(self.root / "volcano_summary.csv")
        self.assertEqual(summary.contrast.nunique(), 3)
        self.assertEqual(set(summary.method), {"Filter", "PACS3"})
        data = pd.read_csv(self.root / "differential.csv")
        self.assertTrue((data.up == (data.fdr.lt(.05) & data.log2FC.ge(1))).all())
        self.assertTrue((data.down == (data.fdr.lt(.05) & data.log2FC.le(-1))).all())
        fig = volcano_plot(data[data.contrast == 1])
        self.assertEqual(len(fig.axes), 2)
        self.assertIn("Filter", fig.axes[0].get_title())

    def test_materials_are_independent_units(self):
        diff, reason = differential(self.y, self.meta)
        self.assertIsNone(reason)
        self.assertTrue(diff.n_reference.eq(2).all())
        self.assertTrue(diff.n_comparison.eq(2).all())
        self.assertTrue(diff.fdr.between(0, 1).all())
        self.assertEqual(diff.loc[diff.protein.eq("p"), "log2FC"].item(), 4)

    def test_no_repeat_does_not_hide_known_groups(self):
        self.meta["material_id"] = self.meta.index
        stats, info = evaluate(self.y, self.meta, {"repeat": False}, self.y, self.root / "known")
        self.assertIsNone(stats["median_study_cv_pct"])
        self.assertNotIn("diff_skip", info)

    def test_manifest_roundtrip_and_tampering(self):
        meta = self.meta.rename(columns={"material_id": "sample_name", "biological_group": "group"})
        meta.rename_axis("sample_id").to_csv(self.root / "m.csv")
        np.exp2(self.y.T).rename_axis("Protein.Group").to_csv(self.root / "pg.csv")
        cfg = dict(metadata="m.csv", protein="pg.csv", repeat=True, has_biogrp=True)
        opts = dict(precursors=False, helps=None, min_study=1, pipelines={"first": {"normalize": "median"}})
        opts["quality_plots"] = {"filtered": ["box"], "normalized": ["cv"]}
        manifest = run_dataset(self.root, cfg, opts, self.root / "out", self.root / "report", "trial")
        self.assertFalse((manifest.parent / "analysis").exists())
        self.assertFalse((manifest.parent / "metrics.csv").exists())
        self.assertTrue((self.root / "report" / self.root.name / "trial/metrics.csv").is_file())
        check(manifest)
        generate(manifest.parent.parent, self.root / "rebuilt")
        collect([manifest, manifest.parent], self.root / "bench")
        self.assertEqual(len(pd.read_csv(self.root / "bench/stages.csv")), 2)
        self.assertTrue((self.root / "rebuilt/figures/filtered_diff.png").exists())
        self.assertTrue((self.root / "rebuilt/figures/filtered_qa_box.png").exists())
        self.assertTrue((self.root / "rebuilt/figures/first__normalized_qa_cv.png").exists())
        path = manifest.parent / "first/normalized.csv"
        data = pd.read_csv(path, index_col=0)
        data.iloc[0, 0] = np.nan
        data.to_csv(path)
        with self.assertRaises(ValueError):
            check(manifest)
