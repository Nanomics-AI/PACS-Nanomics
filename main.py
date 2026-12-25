"""从数据清单和实验配置启动筛选、算法、指标和报告。"""
import argparse
import sys
from runtime import Runtime, runtime
from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import yaml

from data.dataset import load_info
from data.files import require, resolve_file, save
from data.prepare import prepare
from metrics.native import diagnostics
from metrics.stage import evaluate
from models.stages import execute, parse_steps
from report.summary import generate

ROOT = Path(__file__).resolve().parent
LABELS = {"filtered": "筛选后的 log2 丰度", "normalized": "归一化观测值",
          "corrected": "校正后的观测值", "imputed": "仅填补研究样本的缺失值"}


def analysis_meta(meta, cfg):
    """只修改建模副本，缺少生物分组时仅向模型传递进样角色。

    Args:
        meta: 原始元数据，保留用户的 group 和 sample_name。
        cfg: 数据集声明，has_biogrp 为假时禁止使用生物分组。
    """
    if cfg.get("has_biogrp", True):
        return meta.copy()
    return meta.assign(biological_group=meta.role)


def run_dataset(folder, cfg, options, output, report, run_id):
    """一次预处理后，各流程分别从同一矩阵开始。

    Args:
        folder: 当前输入目录。
        cfg: 经 load_info 校验的数据集声明。
        options: YAML 算法配置。
        output: 完整结果根目录。
        report: 精简报告根目录。
        run_id: 本次运行标识。
    """
    root = output / folder.name
    out = root / run_id
    out.mkdir(parents=True)
    print(folder.name, out, flush=True)
    save(out / "config.json", dict(data=cfg, options=options))
    y, raw_meta, helps, features = prepare(folder, cfg, options, out / "data")
    meta = analysis_meta(raw_meta, cfg)
    tables = y, meta, helps, features
    metrics, analyses, native = {}, {}, {}
    files = {"config.json": "运行配置", "metrics.csv": "阶段质量统计",
             "data/protein.csv": LABELS["filtered"], "data/metadata.csv": "原始进样与材料映射",
             "data/audit.json": "筛选审计", "analysis/": "各阶段 PCA、重复 CV 与差异分析"}
    for name, label in [("features", "蛋白协变量"), ("help", "log2 HELP"),
                        ("HELP_screen", "HELP 筛选明细")]:
        if (out / "data" / (name + ".csv")).exists():
            files[f"data/{name}.csv"] = label
    if (out / "data/figures").exists():
        files["data/figures/"] = "HELP 诊断"
    metrics["filtered"], analyses["filtered"] = evaluate(y, meta, cfg, y, out / "analysis/filtered")
    for name, steps in options["pipelines"].items():
        print(folder.name, name, steps, flush=True)
        previous = y
        for stage, matrix in execute(tables, steps, options, out / name):
            key = f"{name}/{stage}"
            matrix.to_csv(out / (key + ".csv"))
            files[key + ".csv"] = LABELS[stage]
            metrics[key], analyses[key] = evaluate(
                matrix, meta, cfg, y, out / "analysis" / key,
                before=previous if stage == "imputed" else None)
            previous = matrix
        native[name] = diagnostics(out / name, y, meta, cfg.get("repeat", True))
        for work in (out / name).iterdir():
            if work.is_dir():
                files[work.relative_to(out).as_posix() + "/"] = "模型输入、日志与原生结果"
    pd.DataFrame.from_dict(metrics, orient="index").to_csv(out / "metrics.csv", index_label="stage")
    result = dict(dataset=folder.name, run=run_id, files=files, metrics=metrics,
                  analyses=analyses, native=native, pipelines=options["pipelines"],
                  audit=json.loads((out / "data/audit.json").read_text(encoding="utf8")),
                  pacs={k: v["status"] for k, v in native.items() if "status" in v})
    save(out / "results.json", result)
    generate(out / "results.json", report / folder.name / run_id)
    save(root / "results.json", dict(result, base=run_id))
    return out / "results.json"


def validate(options, folder, cfg):
    """在拟合前核对所有启用步骤及其依赖。

    Args:
        options: 算法配置。
        folder: 输入目录。
        cfg: 对应的数据集声明。
    """
    require(type(options["min_study"]) is int and options["min_study"] >= 0,
            "min_study 需为非负整数")
    for key, enabled in [("peptide", options["precursors"]), ("helps", options["helps"])]:
        if enabled:
            require(cfg.get(key), f"{folder.name} 未声明 {key} 文件")
            resolve_file(folder, cfg[key])
    if options.get("filter", False):
        require(cfg.get("peptide"), f"{folder.name} 未声明 peptide 文件，无法过滤")
        resolve_file(folder, cfg["peptide"])
    for name, steps in options["pipelines"].items():
        require(name.isidentifier() and name.lower() not in {"data", "analysis", "filtered"},
                f"无效流程名 {name}")
        norm, correct, impute = parse_steps(steps)
        if norm in ("normalization-only", "pacs"):
            require(options["helps"], "PACS 需要配置 HELP 筛选")
        if correct == "omicsGMF" or impute == "omicsGMF":
            require(type(options.get("rank")) is int and options["rank"] > 0, "rank 需为正整数")


def parse_args(argv=None):
    """解析运行、模拟和独立复核参数。

    Args:
        argv: 传入参数列表供测试或其他 Python 程序调用，默认读取命令行。
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--prepare-only", action="store_true", help="只运行前处理和质量统计")
    tasks.add_argument("--imputation", type=Path, metavar="YAML", help="按指定模拟配置运行插补实验")
    tasks.add_argument("--verify", type=Path, nargs="+", metavar="RUN", help="复核普通或插补运行目录")
    tasks.add_argument("--report", type=Path, metavar="RUN", help="从普通或插补运行目录重建报告")
    tasks.add_argument("--benchmark", type=Path, nargs="+", metavar="RUN", help="比较指定的常规运行")
    parser.add_argument("--dest", type=Path, help="重建报告或比较表的保存目录")
    inputs = parser.add_argument_group("数据与算法")
    inputs.add_argument("--config", type=Path, default=ROOT / "config/default.yaml", help="算法 YAML，默认 config/default.yaml")
    inputs.add_argument("--dataset", nargs="+", help="数据集名称，默认选择清单中所有有效项")
    inputs.add_argument("--input-dir", type=Path, default=ROOT / "input", help="含 data_info.json 的输入目录")
    inputs.add_argument("--output-dir", type=Path, default=ROOT / "output", help="完整结果根目录")
    inputs.add_argument("--report-dir", type=Path, default=ROOT / "report", help="精简报告根目录")
    inputs.add_argument("--seed", type=int, help="覆盖算法随机种子")
    inputs.add_argument("--rank", type=int, help="覆盖 omicsGMF 秩")
    inputs.add_argument("--min-study", type=int, help="覆盖最少研究进样数")
    inputs.add_argument("--helps", help="覆盖 HELP 筛选方法，none 表示关闭")
    inputs.add_argument("--precursors", action=argparse.BooleanOptionalAction, help="启用或关闭前体筛选")
    inputs.add_argument("--filter", action=argparse.BooleanOptionalAction, help="启用或关闭肽段过滤")
    inputs.add_argument("--plot", action=argparse.BooleanOptionalAction, help="启用或关闭 HELP 诊断图")
    sim = parser.add_argument_group("插补实验")
    select = sim.add_mutually_exclusive_group()
    select.add_argument("--masks-only", action="store_true", help="仅生成掩码")
    select.add_argument("--cases", nargs="+", help="仅拟合指定的模拟轮次")
    sim.add_argument("--mistot", type=float, help="目标缺失率")
    sim.add_argument("--mnar", type=float, nargs="+", help="MNAR 参数列表，0 为纯 MCAR，1 为纯 MNAR")
    sim.add_argument("--repeats", type=int, help="各参数的重复次数")
    sim.add_argument("--simulation-seed", type=int, help="遮蔽随机种子，与算法种子独立")
    sim.add_argument("--protein-limit", type=int, help="仅使用筛选后的前 N 个蛋白进行试跑")
    tools = parser.add_argument_group("解释器与库")
    tools.add_argument("--pacs-python", default=sys.executable, help="PACS 使用的 Python，默认当前解释器")
    tools.add_argument("--rscript", default="Rscript", help="Rscript 可执行文件，默认从 PATH 查找")
    tools.add_argument("--mask-rscript", help="单独指定本机遮蔽模拟 Rscript，默认跟随 --rscript")
    tools.add_argument("--gmf-library", help="omicsGMF 的 R 包库目录，使用 WSL 时传 Linux 路径")
    tools.add_argument("--gmf-wsl", action="store_true", help="仅 Windows 可选，在 WSL 中运行 R")
    args = parser.parse_args(argv)
    if args.dest and not (args.report or args.benchmark):
        parser.error("--dest 仅用于 --report 或 --benchmark")
    if args.gmf_wsl and sys.platform != "win32":
        parser.error("--gmf-wsl 仅适用于 Windows，在本机直接使用 --rscript")
    if not args.imputation and (args.masks_only or args.cases or any(
            getattr(args, key) is not None for key in
            ("mistot", "mnar", "repeats", "simulation_seed", "protein_limit"))):
        parser.error("模拟参数需要配合 --imputation YAML")
    return args


def _executable(value):
    """将显式相对路径转为绝对路径，单独的程序名留给 PATH 查找。"""
    if value and ("/" in value or "\\" in value):
        return str(Path(value).expanduser().absolute())
    return value


def _existing_results(args):
    """从 args 指定的已有结果重建报告或复核，跳过输入和模型加载。"""
    if args.verify:
        from metrics.imputation.verify import check as check_simulation
        from verify_results import check
        for source in args.verify:
            if (source / "simulation.json").is_file():
                check_simulation(source)
            else:
                check(source)
    elif args.benchmark:
        from report.benchmark import collect
        collect(args.benchmark, args.dest or args.report_dir / "benchmark")
    elif (args.report / "simulation.json").is_file():
        from report.imputation import generate as simulation_report
        source = args.report.resolve()
        simulation_report(source, args.dest or args.report_dir / source.parents[1].name / "imputation" / source.name)
    else:
        from report.summary import load
        result, _ = load(args.report)
        generate(args.report, args.dest or args.report_dir / result["dataset"] / result["run"])


def _run(args):
    """按 args 选择流程。命令行覆盖指定的 YAML 项，原文件保持不变。"""
    options = yaml.safe_load(args.config.read_text(encoding="utf8"))
    for key in ("seed", "rank", "min_study", "helps", "precursors", "plot", "filter"):
        value = getattr(args, key)
        if value is not None:
            options[key] = None if key == "helps" and value.lower() == "none" else value
    if args.prepare_only:
        options["pipelines"] = {}
    if args.imputation:
        from imputation_benchmark import benchmark
        spec = yaml.safe_load(args.imputation.read_text(encoding="utf8"))
        for key in ("mistot", "mnar", "repeats", "protein_limit"):
            if getattr(args, key) is not None:
                spec[key] = getattr(args, key)
        if args.simulation_seed is not None:
            spec["seed"] = args.simulation_seed
    inputs = args.input_dir.resolve()
    info = load_info(inputs / "data_info.json", inputs)
    selected = args.dataset or list(info)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for name in selected:
        require(name in info, f"数据集未配置 {name}")
        validate(options, inputs / name, info[name])
    for name in selected:
        cfg = info[name]
        if not args.imputation:
            run_dataset(inputs / name, cfg, options, args.output_dir, args.report_dir, run_id)
            continue
        out = args.output_dir / name / "imputation" / run_id
        print(name, out, flush=True)
        y, meta, helps, features = prepare(inputs / name, cfg, options, out / "data")
        save(out / "config.json", dict(data=cfg, options=options))
        tables = y, analysis_meta(meta, cfg), helps, features
        benchmark(tables, cfg, options, spec, out, masks_only=args.masks_only, cases=args.cases)
        if not args.masks_only:
            from report.imputation import generate as simulation_report
            simulation_report(out, args.report_dir / name / "imputation" / run_id)


def main(argv=None):
    """统一命令入口。argv 可由其他 Python 程序传入，省略时使用命令行。"""
    args = parse_args(argv)
    if args.verify or args.report or args.benchmark:
        return _existing_results(args)
    library = args.gmf_library
    if library and not args.gmf_wsl:
        library = str(Path(library).expanduser().resolve())
    selected = Runtime(pacs_python=_executable(args.pacs_python),
                       rscript=args.rscript if args.gmf_wsl else _executable(args.rscript),
                       mask_rscript=_executable(args.mask_rscript),
                       gmf_library=library, gmf_wsl=args.gmf_wsl)
    token = runtime.set(selected)
    try:
        _run(args)
    finally:
        runtime.reset(token)


if __name__ == "__main__":
    main()

