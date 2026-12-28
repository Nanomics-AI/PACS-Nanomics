"""验证新旧入口、阶段依赖和历史结果隔离。"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

import main
from pipeline import workflow
from reporting import run_report
from metrics.normalization import normalization_cv, normalization_density
from metrics.run_metrics import benchmark
from models.baseline_normalization import normalize
from visualization.Distribution_plotting import normalization_panel
from visualization.comparison_plots import qc_plot, stage_cv_plot
from metrics.scoring import stage_cv, summarize


class WorkflowTest(unittest.TestCase):
    """所有试验数据均来自临时目录。"""

    def setUp(self):
        """准备不含原始输入和算法环境的运行目录。"""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.file = self.root / "flow.yaml"
        self.args = ["--config", str(self.file), "--output-dir", str(self.root / "output"),
                     "--report-dir", str(self.root / "reports")]
        self.plan = {"mode": "analysis", "run_id": "sample_run", "output": {"dpi": 70, "formats": ["png"]}}
        self.file.write_text(yaml.safe_dump(self.plan), encoding="utf8")

    def test_directory_priority(self):
        """命令行覆盖环境变量，未设置时使用项目目录。"""
        with patch.dict(os.environ, {"PACS_INPUT": "in", "PACS_OUTPUT": "out", "PACS_REPORT": "reports"}):
            args = main.parse_args(["--output-dir", "chosen"])
            self.assertEqual((args.input_dir, args.output_dir), (Path("in"), Path("chosen")))
            self.assertEqual(main.parse_args([]).output_dir, Path("out"))
            self.assertEqual(main.parse_args([]).report_dir, Path("reports"))
            self.assertEqual(main.parse_args(["--report-dir", "chosen"]).report_dir, Path("chosen"))
        with patch.dict(os.environ, {"PACS_INPUT": "", "PACS_OUTPUT": "", "PACS_REPORT": ""}):
            self.assertEqual(main.parse_args([]).input_dir, Path(__file__).resolve().parents[1] / "input")
            self.assertEqual(main.parse_args([]).report_dir, Path(__file__).resolve().parents[1] / "report")

    def test_qc_plot(self):
        """比例刻度与抖动范围不改变原始百分数表，默认无统计横线。"""
        cv = pd.DataFrame({"Raw": np.linspace(1, 200, 500), "PACS3": np.linspace(2, 60, 500)})
        ax = qc_plot(cv).axes[0]
        self.assertEqual(ax.get_xticklabels()[0].get_text(), "Filter")
        self.assertNotIn("%", ax.get_ylabel())
        self.assertFalse(ax.texts)
        self.assertLess(ax.get_ylim()[1], 3)
        for i, points in enumerate(ax.collections):
            x, y = points.get_offsets().T
            self.assertLess(np.abs(x-i).max(), .26)
            self.assertAlmostEqual(x.mean(), i, delta=.02)
            np.testing.assert_allclose(y, cv.iloc[:, i] / 100)
        tests = pd.DataFrame([dict(method="PACS3", reference="Raw", metric="QC CV", stars="***")])
        self.assertEqual(qc_plot(cv, tests).axes[0].texts[0].get_text(), "***")

    def test_switches(self):
        """禁用下游不改变算法参数，CLI 可重新开启 YAML 禁用项。"""
        args = main.parse_args(["--no-imputation", "--enable-figures"])
        plan, opts = workflow.resolve({"mode": "experiment+analysis", "workflow": {"figures": False}}, args)
        self.assertTrue(plan["workflow"]["figures"])
        self.assertNotIn("impute", opts["pipelines"]["PACS3"])
        self.assertEqual(opts["pipelines"]["PACS3"]["qc_policy"], "pooled")
        with self.assertRaisesRegex(ValueError, "依赖"):
            workflow.resolve({"mode": "experiment"}, main.parse_args(["--no-correction", "--enable-imputation"]))
        with self.assertRaisesRegex(ValueError, "禁止"):
            workflow.resolve(self.plan, main.parse_args(["--enable-normalization"]))

    def test_density_shared_limits(self):
        """不同角色共用分箱和坐标，后画的研究样本高峰不能被截断。"""
        meta = pd.DataFrame(dict(role=["calibration", "study"], plate=[1, 2]))
        values = pd.DataFrame([np.arange(12.), [2.] * 11 + [np.nan]])
        density = normalization_density({"Raw": values, "PACS3": values + 1}, meta)
        for _, curve in density.groupby(["method", "sample_id"]):
            width = curve.log2_intensity.diff().dropna().iloc[0]
            self.assertAlmostEqual(curve.density.sum() * width, 1.)
        fig = normalization_panel(density)
        self.assertEqual(len(fig.axes), 4)
        for ax in fig.axes:
            self.assertGreater(ax.get_ylim()[1], density.density.max())

    def test_stage_changes(self):
        """逐方法重置基线，区分相邻降幅与累计降幅，未测得重复时不补零。"""
        frame = pd.DataFrame({"median_qc_cv_pct": [20, 10, 12, 12, 15],
                              "median_study_cv_pct": np.nan},
                             index=["filtered", "PACS3/normalized", "PACS3/corrected",
                                    "PACS3/imputed", "omicsGMF/normalized"])
        changes = stage_cv(frame)
        self.assertEqual(set(changes.group), {"QC"})
        np.testing.assert_allclose(changes.median_cv, [.10, .12, .12, .15])
        np.testing.assert_allclose(changes.step_reduction_pct, [50, -20, 0, 25])
        np.testing.assert_allclose(changes.total_reduction_pct, [50, 40, 40, 25])

    def test_normalization_boxplot(self):
        """使用共同完整蛋白和保存的初始校准，散点落在各自箱体宽度内。"""
        y = pd.DataFrame([[1., 2., 3., 4.], [2., 2., 5., 2.], [3., 4., 5., 6.]])
        qc = pd.Series([True, True, False])
        helps = y.copy()
        helps.iloc[0, 1] = np.nan
        helps.iloc[1, 0] = 1.
        saved = {"Raw": y, "PACS3": helps, "omicsGMF": normalize(y, "center-median")}
        result = normalization_cv(saved, qc)
        self.assertEqual(list(result), ["Raw", "center-median", "center-mean", "quantile", "HELPs"])
        self.assertEqual(list(result.index), [0, 2, 3])
        self.assertEqual(result.loc[0, "HELPs"], 0.)
        for method in ("center-median", "center-mean", "quantile"):
            values = np.exp2(normalize(y, method).loc[qc, result.index])
            np.testing.assert_allclose(result[method], values.std()/values.mean())
        axis = qc_plot(result, normalization=True).axes[0]
        for i, scatter in enumerate(axis.collections):
            x, v = scatter.get_offsets().T
            self.assertLess(np.abs(x-i).max(), .26)
            np.testing.assert_allclose(v, result.iloc[:, i])

    def test_cv_interval_uses_observed_values(self):
        """四分位误差线沿用共同观测，插补不能扩大可评估集合。"""
        meta = pd.DataFrame({"role": ["calibration", "calibration", "study"]})
        y = pd.DataFrame([[1., 2., 3., np.nan], [2., 2., 5., 2.], [3., 4., 5., 6.]])
        raw = summarize(y, meta, repeat=False)
        filled = summarize(y.fillna(9), meta, repeat=False, observed=y.notna())
        frame = pd.DataFrame([raw, filled], index=["filtered", "PACS3/imputed"])
        data = stage_cv(frame)
        linear = np.exp2(y.iloc[:2, :3])
        lo, hi = (linear.std() / linear.mean()).quantile([.25, .75])
        np.testing.assert_allclose(data.loc[0, ["raw_q25", "raw_q75", "q25", "q75"]].astype(float),
                                   [lo, hi, lo, hi])
        axis = stage_cv_plot(data).axes[0]
        self.assertEqual(axis.get_xticklabels()[0].get_text(), "Filter")
        self.assertEqual(len(axis.containers), 2)
        for bars in axis.containers:
            self.assertTrue(bars.has_yerr)
            np.testing.assert_allclose(bars.lines[2][0].get_segments()[0][:, 1], [lo, hi])

    def test_filter_summary(self):
        """按快照区分进样判定、Study 次数和真实生物组的检出率。"""
        stages = pd.DataFrame([dict(runs=10, proteins=8)])
        audit = dict(sample_filter=dict(min_proteins=0, input_runs=10, dropped_study=0),
                     protein_filter=dict(min_study=3, min_study_fraction=.25, by_group=True,
                                         candidates=12, retained=8))
        html = run_report.filter_summary({"options": {}}, stages, audit)
        self.assertIn("至少在 3 次 Study 进样中检出，QC 不计入次数", html)
        self.assertIn("至少一个生物组内检出比例至少为 25.00%", html)
        self.assertIn("剔除 4 个", html)

    def test_illegal_before_input(self):
        """错误算法组合应在原始清单读取前报告流程名称。"""
        config = {"pipelines": {"invalid": {"normalize": "helps-adaptive", "correct": "omicsGMF"}}}
        self.file.write_text(yaml.safe_dump(config), encoding="utf8")
        with patch("main.load_info", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "invalid.*HELPs"):
            main.main(self.args)

    def test_analysis_only(self):
        """仅依赖结果快照，关闭绘图后可独立重绘和重建报告。"""
        run = self.root / "output/validation/new_dataset/sample_run"
        (run / "data").mkdir(parents=True)
        _, preset = workflow.resolve({"mode": "experiment"}, main.parse_args([]))
        manifest = dict(dataset="new_dataset", run=run.name, pipelines=preset["pipelines"])
        cfg = dict(data=dict(has_biogrp=False, repeat=False), options=preset)
        for file, obj in [("results", manifest), ("config", cfg)]:
            (run / f"{file}.json").write_text(json.dumps(obj), encoding="utf8")
        raw = pd.DataFrame(np.random.default_rng(0).normal(size=(10, 5)))
        raw.to_csv(run / "data/protein.csv")
        pd.DataFrame(dict(role=["calibration"]*4 + ["study"]*6, plate=[1,2]*5,
                          biological_group=list("abcdefghij"))).to_csv(run / "data/metadata.csv")
        for method in manifest["pipelines"]:
            (run / method).mkdir()
            for stage in ["normalized", "corrected", "imputed"]:
                raw.to_csv(run / method / f"{stage}.csv")
        primary = run / "PACS3/pacs/fit/primary"
        native = run / "omicsGMF/omicsGMF"
        primary.mkdir(parents=True)
        native.mkdir()
        pd.DataFrame(dict(rank=[1, 2], mean_rmse=[0.2, 0.3], selected=[True, False])).to_csv(
            primary / "rank_selection.csv", index=False)
        pd.DataFrame(dict(ncomp=[1, 1, 2, 2], mse=[0.3, 0.4, 0.2, 0.2],
                          selected=[False, False, True, True])).to_csv(native / "rank_selection.csv", index=False)
        with patch("main.load_info", side_effect=AssertionError), patch("pipeline.experiment.execute", side_effect=AssertionError):
            main.main(self.args + ["--no-figures", "--no-report"])
            dest = next((self.root / "reports").rglob("tests.csv")).parent
            self.assertFalse((self.root / "output/paper").exists())
            self.assertFalse((dest / "qc_cv.png").exists())
            self.assertFalse((dest / "index.html").exists())
            # 禁用其他阶段入口，确保单独执行时连导入也不依赖它们。
            with patch.dict("sys.modules", {"metrics.run_metrics": None, "reporting.run_report": None}):
                main.main(self.args + ["--only", "figures"])
            with patch.dict("sys.modules", {"metrics.run_metrics": None, "visualization.run_figures": None}):
                main.main(self.args + ["--only", "report"])
            self.assertTrue((dest / "qc_cv.png").exists())
            html = (dest / "index.html").read_text(encoding="utf8")
            assets = Path(__file__).resolve().parents[1] / "reporting"
            for filename in ("paper.css", "paper.js"):
                self.assertIn((assets / filename).read_text(encoding="utf8"), html)
            ranks = pd.read_csv(dest / "rank_selection.csv")
            self.assertEqual(ranks.loc[ranks.selected].set_index("method")["rank"].to_dict(),
                             {"PACS3": 1, "omicsGMF": 2})
            self.assertLess(html.index("Project overview"), html.index('<section id="algorithms">'))
            self.assertIn("6 / 4 / 10", html)
            self.assertIn("筛选标准与结果", html)
            self.assertIn("本次没有可计算跨板 CV 的重复 Study 材料", html)
            self.assertNotIn("Raw", html)
            self.assertNotIn("·", html)
            self.assertNotIn("火山图", html)
            self.assertFalse((dest / "volcano_summary.csv").exists())
            self.assertIn("<td>Filter</td>", html)
            self.assertIn("<h2>Project overview</h2>", html)
            self.assertNotIn("常规实验入选模型", html)
            self.assertNotIn("常规实验各候选秩与验证误差", html)
            self.assertIn("Study RMSE", html)
            self.assertIn("GMF CV MSE", html)
            self.assertEqual(html.count("模型纳入板号（plate）以估计板效应。由于本数据集未提供生物分组，"
                                        "模型使用进样类型（Study / QC）作为受保护的分组变量，"
                                        "以保留研究样本与质控样本之间的丰度差异。"), 2)
            self.assertIn("rank_selection.csv", html)
            self.assertFalse((dest / "PACS_Analysis_Report.pdf").exists())
            self.plan["output"]["report_pdf"] = True
            self.file.write_text(yaml.safe_dump(self.plan), encoding="utf8")
            with patch.object(run_report, "export_pdf") as export:
                main.main(self.args + ["--only", "report"])
                export.assert_called_once_with(dest / "index.html")
            for stem in ("normalization_density", "normalization_cv", "stage_cv"):
                self.assertTrue((dest / f"{stem}.png").exists())
                self.assertIn(f"{stem}.csv", html)
            self.assertFalse((dest / "pca_biological_group.png").exists())
            self.assertIn("new_dataset", html)
            with self.assertRaisesRegex(ValueError, "缺少数据集"):
                main.main(self.args + ["--dataset", "unknown"])

    def test_benchmark_support(self):
        """只评价双方共同预测的遮蔽位，排除自然缺失和未预测位置。"""
        (self.root / "masks").mkdir()
        design = pd.DataFrame([dict(case="one", mnar_weight=0, repeat=1, mcar_count=3, mnar_count=0)])
        design.to_csv(self.root / "masks/design.csv", index=False)
        spec = self.root / "simulation.json"
        spec.write_text(json.dumps(dict(mnar=[0], repeats=1)), encoding="utf8")
        truth = pd.DataFrame([[1., 2., 4., np.nan, 7.]])
        mask = pd.DataFrame([[1, 1, 1, 0, 0]])
        offsets = pd.DataFrame([[1.] * 5])
        saved = {"PACS3": (pd.DataFrame([[0., 1., 99., 9., 6.]]), offsets),
                 "omicsGMF": (pd.DataFrame([[1., 2., np.nan, 8., 6.]]), offsets)}
        cfg = {"options": {"rank": 2}}
        with patch("metrics.run_metrics.load_predictions", return_value=(truth, None, mask, saved, cfg)):
            benchmark(self.root, self.root)
        self.assertFalse((self.root / "imputation_ranks.csv").exists())
        scores = pd.read_csv(self.root / "imputation.csv").query("mechanism == 'ALL'").set_index("method")
        self.assertTrue(scores.common_n.eq(2).all())
        self.assertEqual(scores.at["PACS3", "predicted"], 3)
        self.assertEqual(scores.at["omicsGMF", "predicted"], 2)
        self.assertEqual(scores.at["PACS3", "coverage"], 1)
        self.assertAlmostEqual(scores.at["omicsGMF", "coverage"], 2 / 3)
        np.testing.assert_allclose(scores.common_coverage, 2 / 3)
        self.assertEqual(scores.at["PACS3", "mae"], 0)
        self.assertEqual(scores.at["omicsGMF", "mae"], 1)
        pacs = self.root / "factorial/one"
        gmf = self.root / "one/omicsGMF/omicsGMF"
        pacs.mkdir(parents=True)
        gmf.mkdir(parents=True)
        candidates = pd.DataFrame(dict(rank=[1, 2], mean_rmse=[0.2, 0.3], selected=[True, False]))
        np.savez(pacs / "PACS3.npz", rank_selection=candidates.to_records(index=False))
        pd.DataFrame(dict(ncomp=[1, 1, 2, 2], mse=[0.3, 0.4, 0.2, 0.2],
                          selected=[False, False, True, True])).to_csv(gmf / "rank_selection.csv", index=False)
        cfg["options"]["rank"] = "auto"
        with patch("metrics.run_metrics.load_predictions", return_value=(truth, None, mask, saved, cfg)):
            benchmark(self.root, self.root)
        ranks = pd.read_csv(self.root / "imputation_ranks.csv")
        self.assertEqual(ranks[["PACS3", "omicsGMF"]].values.tolist(), [[1, 2]])
        spec.write_text(json.dumps(dict(mnar=[0], repeats=2)), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "实验设计"):
            benchmark(self.root, self.root)

    def test_experiment_modes(self):
        """同一实验快照只有在联合模式下才进入分析，不读取旧运行编号。"""
        for mode in ("experiment", "experiment+analysis"):
            args = ["--config", f"config/{mode}.yaml", "--dataset", "trial",
                    "--output-dir", str(self.root / "output"), "--report-dir", str(self.root / "report")]
            with patch("main.load_info", return_value={"trial": {}}), patch("main.validate"), \
                    patch("main.run_dataset") as run, patch("pipeline.workflow.analyze") as analyze:
                main.main(args)
                run.assert_called_once()
                self.assertTrue(run.call_args.kwargs["matrices_only"])
                self.assertFalse(run.call_args.args[2]["plot"])
                if mode == "experiment":
                    analyze.assert_not_called()
                else:
                    analyze.assert_called_once()
                    self.assertEqual(analyze.call_args.args[0], run.return_value.parent)
                    self.assertEqual(analyze.call_args.args[2], self.root / "report")
        with self.assertRaisesRegex(ValueError, r"experiment\+analysis"):
            main.main(["--config", "config/experiment.yaml", "--enable-report"])

    def test_metrics_without_graphics(self):
        """防止指标层重新直接引用图形或报告层。"""
        import ast
        for path in (Path(__file__).resolve().parents[1] / "metrics").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    self.assertNotIn(module.split(".")[0], {"matplotlib", "visualization", "reporting"}, path)
