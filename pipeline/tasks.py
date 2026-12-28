"""显式调用的复核、模拟及历史结果汇总任务。"""
from reporting.summary import generate


def existing_results(args):
    """从 args 指定的已有结果重建报告或复核，跳过输入和模型加载。"""
    if args.verify:
        from verification.imputation import check as check_simulation
        from verification.results import check
        for source in args.verify:
            if (source / "simulation.json").is_file():
                check_simulation(source)
            else:
                check(source)
    elif args.validation_report:
        from reporting.validation import generate as validation_report
        validation_report(args.validation_report, args.dest or args.report_dir / "validation")
    elif args.refine_report:
        from reporting.refinement import generate as refine
        refine(args.refine_report, args.dest or args.report_dir / "refinement")
    elif args.factorial_report:
        from reporting.factorial import generate as factorial_report
        factorial_report(args.factorial_report, args.dest or args.report_dir / "factorial")
    elif args.research_report:
        from reporting.research import generate as research_report
        research_report(args.research_report, args.dest or args.report_dir / "research")
    elif args.comparison:
        from reporting.integrated import generate as compare_runs
        compare_runs(args.comparison, args.dest or args.report_dir / "comparison")
    elif args.benchmark:
        from reporting.benchmark import collect
        collect(args.benchmark, args.dest or args.report_dir / "benchmark")
    elif (args.report / "simulation.json").is_file():
        from reporting.imputation import generate as simulation_report
        source = args.report.resolve()
        simulation_report(source, args.dest or args.report_dir / source.parents[1].name / "imputation" / source.name)
    else:
        from reporting.summary import load
        result, _ = load(args.report)
        generate(args.report, args.dest or args.report_dir / result["dataset"] / result["run"])
