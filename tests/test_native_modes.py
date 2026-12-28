"""核对 YAML 两条独立流程与原生模式的对应关系。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from models.presets import experiment_options
from pipeline.cli import parse_args
from pipeline.workflow import resolve

from models.stages import execute, parse_steps


class NativeModesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.y = pd.DataFrame({"p": [1., 4., None], "p2": [2., 5., 6.]}, index=["q", "s", "t"])
        self.meta = pd.DataFrame({"role": ["calibration", "study", "study"]}, index=self.y.index)
        self.features = pd.DataFrame({"peptide_length": [10, 15]}, index=self.y.columns)
        self.tables = self.y, self.meta, None, self.features
        self.meta.attrs["repeat"] = True
        self.options = experiment_options()
        self.assertEqual(self.options["pipelines"]["PACS3"]["qc_policy"], "pooled")

    @patch("models.stages.gmf.run")
    @patch("models.stages.pacs.run")
    def test_isolated_pipelines(self, pacs, gmf):
        baseline = self.root / "fixed.csv"
        (self.y - 1).to_csv(baseline)
        joint = self.y - 2
        joint.attrs["normalization_only_path"] = baseline
        pacs.return_value = joint, joint.fillna(8)
        gmf.return_value = self.y - 3, (self.y - 3).fillna(7)
        results = {name: dict(execute(self.tables, steps, self.options, self.root / name))
                   for name, steps in self.options["pipelines"].items()}
        self.assertEqual(list(results["PACS3"]), ["normalized", "corrected", "imputed"])
        self.assertEqual(list(results["omicsGMF"]), ["normalized", "corrected", "imputed"])
        self.assertEqual(results["PACS3"]["normalized"].loc["s", "p"], 3)
        self.assertEqual(results["PACS3"]["corrected"].loc["s", "p"], 2)
        self.assertEqual(results["PACS3"]["imputed"].loc["t", "p"], 8)
        self.assertEqual(results["omicsGMF"]["imputed"].loc["t", "p"], 7)
        pacs.assert_called_once()
        gmf.assert_called_once()
        pd.testing.assert_frame_equal(pacs.call_args.args[0], self.y)
        pd.testing.assert_frame_equal(gmf.call_args.args[0], results["omicsGMF"]["normalized"])
        for call in (pacs.call_args, gmf.call_args):
            self.assertTrue(call.args[-1])
        self.assertFalse(pacs.call_args.kwargs["basic"])
        self.assertIs(pacs.call_args.args[3], self.features)
        self.assertIs(gmf.call_args.kwargs["features"], self.features)

        for name in ("PACS3", "omicsGMF"):
            config = {"mode": "experiment", "feature_covariates": {name: False}}
            _, options = resolve(config, parse_args([]))
            for method, steps in options["pipelines"].items():
                dict(execute(self.tables, steps, options, self.root / f"{name}_off_{method}"))
            self.assertIs(pacs.call_args.args[3], None if name == "PACS3" else self.features)
            self.assertIs(gmf.call_args.kwargs["features"], None if name == "omicsGMF" else self.features)

    def test_invalid_feature_switches(self):
        """拒绝拼错的方法名和字符串形式的开关。"""
        for switches in ({"omicsGMF": "false"}, {"PACS": True}, False):
            with self.assertRaisesRegex(ValueError, "feature_covariates"):
                resolve({"mode": "experiment", "feature_covariates": switches}, parse_args([]))

    def test_no_skipping_joint_correction(self):
        with self.assertRaises(ValueError):
            parse_steps(dict(normalize="normalization-only", impute="joint-imputation"))

    @patch("models.stages.pacs.run")
    def test_basic(self, pacs):
        pacs.return_value = self.y, None
        stages = dict(execute(self.tables, {"normalize": "normalization-only"},
                              self.options, self.root / "basic"))
        self.assertEqual(list(stages), ["normalized"])
        self.assertTrue(pacs.call_args.kwargs["basic"])
        self.assertFalse(pacs.call_args.args[-1])
