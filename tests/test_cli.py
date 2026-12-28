"""测试单一入口的参数优先级、路径处理和运行时隔离。"""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import main
from pipeline.runtime import Runtime, runtime


class CommandLineTest(unittest.TestCase):
    def test_native_defaults(self):
        args = main.parse_args([])
        self.assertEqual(args.pacs_python, sys.executable)
        self.assertEqual(args.rscript, "Rscript")
        self.assertFalse(args.gmf_wsl)
        self.assertEqual(Runtime().r_command(), ["Rscript"])

    def test_explicit_tools_and_reset(self):
        old = runtime.get()
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp) / "custom path" / "python"
            def inspect(args):
                self.assertEqual(runtime.get().pacs_python, str(tool))
                self.assertEqual(runtime.get().r_command(), ["myR"])
                self.assertEqual(runtime.get().r_command(masks=True), ["basicR"])
                raise ValueError("测试异常")
            with patch("main._run", inspect), self.assertRaisesRegex(ValueError, "测试异常"):
                main.main(["--pacs-python", str(tool), "--rscript", "myR", "--mask-rscript", "basicR"])
        self.assertIs(runtime.get(), old)

    @patch("main.run_dataset")
    @patch("main.validate")
    @patch("main.load_info", return_value={"d": {}})
    def test_yaml_overrides(self, info, validate, run):
        main.main(["--config", "config/experiment.yaml", "--dataset", "d", "--rank", "4", "--seed", "7", "--min-study", "5",
                   "--no-plot", "--no-precursors", "--output-dir", "custom output"])
        opts = run.call_args.args[2]
        self.assertEqual(opts["feature_covariates"], {"PACS3": False, "omicsGMF": False})
        self.assertEqual([opts[k] for k in ["rank", "seed", "min_study", "plot", "precursors"]],
                         [4, 7, 5, False, False])
        self.assertEqual(run.call_args.args[3], Path("custom output/validation"))

    def test_bad_combinations(self):
        with redirect_stderr(StringIO()):
            for argv in (["--cases", "x"], ["--prepare-only", "--imputation", "a"],
                         ["--mnar", "0.5"], ["--dest", "folder"]):
                with self.assertRaises(SystemExit):
                    main.parse_args(argv)

    def test_reports_skip_raw_inputs(self):
        with patch("main.load_info", side_effect=AssertionError), patch("reporting.benchmark.collect") as collect:
            main.main(["--benchmark", "first", "second", "--dest", "out"])
            collect.assert_called_once_with([Path("first"), Path("second")], Path("out"))
