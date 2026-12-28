import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from data.help import filter_helps
from data.filter import filter_proteins_by_peptide, screen_samples
from data.prepare import prepare
from data.read_file import read_metadata, read_protein
from data.files import resolve_file
from data.verify import verify
from main import run_dataset
from models.stages import execute, fill_study, median_normalize


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        meta = pd.DataFrame(dict(sample_id=["q1", "q2", "s1", "s2"],
                                 sample_name=["pool", "pool", "sample", "sample"],
                                 group=["QC", "QC", "A", "B"], plate=[1, 2, 1, 2]))
        meta.to_csv(self.root / "meta.csv", index=False)
        self.meta = read_metadata(self.root / "meta.csv")
        self.y = pd.DataFrame([[1., np.nan], [2., 4.], [3., np.nan], [4., 6.]],
                              index=self.meta.index, columns=["a", "b"])
        pg = np.exp2(self.y.T.iloc[:, ::-1])
        pg.columns = pg.columns.astype(str)
        pg.rename_axis("Protein.Group").to_csv(self.root / "prefix.pg.tsv", sep="\t")

    def test_mapping(self):
        self.assertEqual(self.meta.material_id.tolist(), ["pool", "pool", "sample", "sample"])
        path = resolve_file(self.root, "pg.tsv")
        y = read_protein(path, self.meta)
        np.testing.assert_allclose(self.y.to_numpy(), y.T.to_numpy())
        (self.root / "more.pg.tsv").touch()
        with self.assertRaises(FileNotFoundError):
            resolve_file(self.root, "pg.tsv")

    def test_sample_screen(self):
        """按蛋白数量筛选，保留低检出 QC 和恰好达到阈值的研究进样。"""
        cfg = dict(metadata="meta.csv", protein="pg.tsv")
        options = dict(precursors=False, helps=None, min_study=1, min_proteins=2)
        out = self.root / "out"
        y, meta, _, _ = prepare(self.root, cfg, options, out)
        self.assertEqual(meta.index.tolist(), ["q1", "q2", "s2"])
        self.assertTrue(y.index.equals(meta.index))
        screen = pd.read_csv(out / "sample_screen.csv")
        self.assertEqual(screen.detected_proteins.tolist(), [1, 2, 1, 2])
        self.assertEqual(screen.kept.tolist(), [True, True, False, True])
        self.assertTrue(screen_samples(self.y.T, self.meta, 0).kept.all())
        for threshold in (-1, 1.5, True, 3):
            with self.assertRaisesRegex(ValueError, "min_proteins"):
                screen_samples(self.y.T, self.meta, threshold)

    def test_sample_id_alignment(self):
        """仅在声明转换时统一编号，并阻止两个原始编号指向同一进样。"""
        cfg = dict(metadata="meta.csv", protein="pg.tsv", sample_id_hyphen_to_underscore=True)
        options = dict(precursors=False, helps=None, min_study=1)
        raw = pd.read_csv(self.root / "meta.csv")
        raw.loc[2, "sample_id"] = "s-1"
        raw.to_csv(self.root / "meta.csv", index=False)
        pg = pd.read_csv(self.root / "prefix.pg.tsv", sep="\t")
        pg.rename(columns={"s1": "s_1"}).to_csv(self.root / "prefix.pg.tsv", sep="\t", index=False)
        _, meta, _, _ = prepare(self.root, cfg, options, self.root / "out")
        self.assertEqual(meta.loc["s_1", "original_sample_id"], "s-1")
        raw.loc[3, "sample_id"] = "s_1"
        raw.to_csv(self.root / "meta.csv", index=False)
        with self.assertRaisesRegex(ValueError, "sample_id 重复"):
            prepare(self.root, cfg, options, self.root / "out")

    def test_peptide_filter_counts_retained_runs_only(self):
        """注释和已排除的进样不能让未检出的肽段通过筛选。"""
        path = self.root / "pr.csv"
        pd.DataFrame({"Protein.Group": ["a", "b"], "Genes": ["x", "y"],
                      "s1": [1, 1], "s2": [0, 1]}).to_csv(path, index=False)
        pg = filter_proteins_by_peptide(self.y.T[["s2"]], path, {})
        self.assertEqual(pg.index.tolist(), ["b"])

    def test_help_fallback(self):
        rows = [(run, str(i), 7, "PASS", 3, 99.) for run in self.meta.index for i in range(5)]
        df = pd.DataFrame(rows, columns=["Sample", "Peptide", "Peak_Scan_Points",
                                        "Peak_Detection_QC_Flag", "N_Common_Transitions", "Accurate_AUC"])
        h = filter_helps(df, self.meta)
        self.assertEqual(h.attrs["HELP_extraction"]["min_scan_points"], 7)
        self.assertEqual(h.shape, (5, 4))

    def test_median(self):
        normalized = median_normalize(self.y)
        verify(self.y, normalized)
        self.assertEqual(normalized.median(axis=1).nunique(), 1)

    def test_fill(self):
        result = fill_study(self.y, self.meta, self.y.fillna(7))
        self.assertTrue(np.isnan(result.loc["q1", "b"]))
        self.assertEqual(result.loc["s1", "b"], 7)
        with self.assertRaises(ValueError):
            fill_study(self.y, self.meta, self.y + 1)
        with self.assertRaises(ValueError):
            verify(self.y, self.y.iloc[::-1])

    @patch("models.stages.gmf.run")
    @patch("models.stages.pacs.run")
    def test_reject_mixed_combination(self, sam, gmf):
        """历史三项列表和新式配置均不得串联两个模型。"""
        for steps in (["pacs", "omicsGMF", "omicsGMF"],
                      {"normalize": "helps-adaptive", "correct": "omicsGMF"},
                      {"normalize": "normalization-only", "impute": "omicsGMF"}):
            with self.assertRaisesRegex(ValueError, "HELPs.*omicsGMF"):
                list(execute((self.y, self.meta, None, None), steps, {}, self.root / "combo"))
        sam.assert_not_called()
        gmf.assert_not_called()

    @patch("models.stages.gmf.run")
    def test_only_fill_keeps_input_precision(self, gmf):
        gmf.return_value = self.y + 1e-13, (self.y + 1e-13).fillna(10)
        output = dict(execute((self.y, self.meta, None, None), {"impute": "omicsGMF"},
                              {"rank": 2, "seed": 0}, self.root / "fill"))
        self.assertFalse(gmf.call_args.kwargs["correct"])
        observed = self.y.notna().to_numpy()
        np.testing.assert_array_equal(output["imputed"].to_numpy()[observed],
                                      self.y.to_numpy()[observed])

    def test_reject_incompatible_prediction(self):
        with self.assertRaises(ValueError):
            list(execute((self.y, self.meta, None, None),
                         {"normalize": "pacs", "correct": "omicsGMF", "impute": "pacs"},
                         {}, self.root / "invalid"))

    def test_without_models(self):
        cfg = {"metadata": "meta.csv", "protein": "pg.tsv"}
        opts = dict(precursors=False, helps=None, min_study=1,
                    pipelines={"basic": ["median", None, None]})
        run_dataset(self.root, cfg, opts, self.root / "out", self.root / "report", "trial")
        dest = self.root / "out" / self.root.name
        result = json.loads((dest / "results.json").read_text(encoding="utf8"))
        for name in result["files"]:
            self.assertTrue((dest / result["base"] / name).exists())

    def test_configs(self):
        files = list((Path(__file__).resolve().parents[1] / "config").rglob("*.yaml"))
        self.assertEqual({p.stem for p in files}, {"experiment", "analysis", "experiment+analysis"})
        self.assertEqual(len(files), 3)
        for path in files:
            config = yaml.safe_load(path.read_text(encoding="utf8"))
            self.assertEqual(config["mode"], path.stem)
            self.assertEqual(config["pipelines"], ["PACS3", "omicsGMF"])
