"""统一入口，默认只分析已保存的 PACS3 与 omicsGMF 结果。"""
from datetime import datetime
from pathlib import Path

import yaml

from data.dataset import load_info
from data.files import require, save
from data.prepare import prepare
from pipeline import workflow
from pipeline.cli import parse_args, executable
from pipeline.experiment import analysis_meta, run_dataset, select_stages, validate
from pipeline.runtime import Runtime, runtime
from pipeline.tasks import existing_results


def _run(args):
    """按 args 选择流程。命令行覆盖指定的 YAML 项，原文件保持不变。"""
    options = yaml.safe_load(args.config.read_text(encoding="utf8"))
    overrides = ("seed", "rank", "min_study", "min_study_fraction", "min_proteins",
                 "helps", "precursors", "plot", "filter")
    auxiliary = args.workflow or args.prepare_only or args.imputation
    if "mode" not in options:
        if isinstance(options.get("pipelines"), dict):
            workflow.check_pipelines(options["pipelines"])
        raise ValueError("配置文件缺少 mode，请使用 config 下的三种工作流之一")
    if auxiliary:
        require((args.mode or options["mode"]) == "experiment",
                "独立实验任务需要 --config config/experiment.yaml")
    plan, options = workflow.resolve(options, args)
    if plan["mode"] == "analysis":
        require(not any(getattr(args, key) is not None for key in overrides),
                "analysis 使用实验快照，不能覆盖算法或筛选参数")
        for run in workflow.discover(args.output_dir, plan, args.dataset):
            workflow.analyze(run, plan, args.report_dir)
        return
    require(not args.plot or plan["mode"] != "experiment", "仅运行算法时不能启用诊断图")
    for key in overrides:
        value = getattr(args, key)
        if value is not None:
            options[key] = None if key == "helps" and value.lower() == "none" else value
    if not options["precursors"]:
        options["feature_covariates"] = dict.fromkeys(options["feature_covariates"], False)
    select_stages(options, args)
    if args.imputation:
        from simulation.imputation_benchmark import benchmark
        spec = dict(seed=20261229, mistot=0.10, mnar=[0, 0.25, 0.5, 0.75, 1], repeats=10)
        for key in ("mistot", "mnar", "repeats", "workers", "protein_limit"):
            if getattr(args, key) is not None:
                spec[key] = getattr(args, key)
        if args.simulation_seed is not None:
            spec["seed"] = args.simulation_seed
    workflow.check_pipelines(options["pipelines"])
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
            result = run_dataset(inputs / name, cfg, options, args.output_dir / plan["source"],
                                 args.report_dir, run_id, matrices_only=True)
            if any(plan["workflow"][k] for k in workflow.ANALYSIS):
                workflow.analyze(result.parent, plan, args.report_dir)
            continue
        out = args.output_dir / plan["source"] / name / "imputation" / run_id
        print(name, out, flush=True)
        y, meta, helps, features = prepare(inputs / name, cfg, options, out / "data")
        save(out / "config.json", dict(data=cfg, options=options))
        tables = y, analysis_meta(meta, cfg), helps, features
        benchmark(tables, cfg, options, spec, out, masks_only=args.masks_only, cases=args.cases)


def main(argv=None):
    """注册当前调用的解释器选项并分派任务，结束后恢复上下文。"""
    args = parse_args(argv)
    if args.factorial or args.validate_pacs or args.validate_fixed:
        if (args.mode or yaml.safe_load(args.config.read_text(encoding="utf8"))["mode"]) != "experiment":
            raise ValueError("模拟拟合需要 experiment 模式")
        from simulation.factorial import benchmark
        return benchmark(args.factorial or args.validate_pacs or args.validate_fixed,
                         1 if args.workers is None else args.workers,
                         validation=bool(args.validate_pacs or args.validate_fixed), fixed=bool(args.validate_fixed))
    if args.verify or args.report or args.benchmark or args.comparison or args.research_report or args.factorial_report or args.refine_report or args.validation_report:
        return existing_results(args)
    library = args.gmf_library
    if library and not args.gmf_wsl:
        library = str(Path(library).expanduser().resolve())
    selected = Runtime(pacs_python=executable(args.pacs_python),
                       rscript=args.rscript if args.gmf_wsl else executable(args.rscript),
                       mask_rscript=executable(args.mask_rscript),
                       gmf_library=library, gmf_wsl=args.gmf_wsl)
    token = runtime.set(selected)
    try:
        if args.resume_simulation:
            require("pacsv303" not in (args.pipelines or []), "旧模拟续跑只支持 PACS3 和 omicsGMF，请使用 --imputation")
            from simulation.paired import resume
            require((args.mode or yaml.safe_load(args.config.read_text(encoding="utf8"))["mode"]) == "experiment",
                    "模拟续跑需要 experiment 模式")
            return resume(args.resume_simulation, 1 if args.workers is None else args.workers,
                          args.pipelines or ["PACS3", "omicsGMF"])
        _run(args)
    finally:
        runtime.reset(token)


if __name__ == "__main__":
    main()
