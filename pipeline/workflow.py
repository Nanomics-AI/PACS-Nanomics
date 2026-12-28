"""解析精简工作流，按实验编号发现结果，调度独立的论文分析步骤。"""
import json
from pathlib import Path

from models.presets import experiment_options

from data.files import require
from models.stages import parse_steps

PROCESSING = ("quality_control", "normalization", "correction", "imputation")
ANALYSIS = ("metrics", "statistics", "figures", "report")
MODES = ("experiment", "analysis", "experiment+analysis")


def check_pipelines(pipelines):
    """在读取原始数据前检查每条流程，错误中保留流程名。"""
    for name, steps in pipelines.items():
        try:
            parse_steps(steps)
        except ValueError as exc:
            raise ValueError(f"流程 {name} 配置错误：{exc}") from exc


def resolve(config, args):
    """合并显式命令行开关与工作流默认值，实验参数仅从预设读取。"""
    unknown = set(config) - {"mode", "source", "run_id", "simulation_id", "pipelines", "rank",
                             "workflow", "output", "imputation_benchmark", "feature_covariates"}
    require(not unknown, f"未知工作流字段 {unknown}")
    mode = args.mode or config["mode"]
    if mode != config["mode"]:
        shared = ["source", "pipelines", "output"]
        if mode != "analysis":
            shared.append("feature_covariates")
        config = {key: config[key] for key in shared if key in config}
    require(mode in MODES, f"无效模式 {mode}")
    plan = dict(config, mode=mode)
    for key in ("source", "run_id", "simulation_id", "imputation_benchmark"):
        value = getattr(args, key)
        if value is not None:
            plan[key] = value
    plan.setdefault("source", "validation")
    plan.setdefault("imputation_benchmark", False)
    require(type(plan["imputation_benchmark"]) is bool, "imputation_benchmark 应为布尔值")
    for key in ("source", "run_id", "simulation_id"):
        if key in plan:
            value = plan[key]
            require(isinstance(value, str) and value and Path(value).name == value and value != ".."
                    and not set(value).intersection("*?[]"), f"{key} 必须是单个目录名")
    if mode == "analysis":
        require("feature_covariates" not in config, "analysis 沿用实验快照中的肽段协变量设置")
        require("rank" not in config, "analysis 沿用已保存的选秩结果，不能设置 rank")
        require("run_id" in plan, "analysis 需要 run_id")
    else:
        require(not plan["imputation_benchmark"], "模拟评价请在 analysis 中指定已有模拟结果")
    plan["workflow"] = stages(mode, config.get("workflow", {}), args)
    names = args.pipelines or config.get("pipelines", ["PACS3", "omicsGMF"])
    if isinstance(names, dict):
        check_pipelines(names)
    require(isinstance(names, list) and names and all(isinstance(x, str) for x in names)
            and len(set(names)) == len(names) and set(names) <= {"PACS3", "omicsGMF"},
            "pipelines 请选择 PACS3、omicsGMF，且不得重复")
    plan["pipelines"] = names
    output = {"dpi": 600, "formats": ["png", "pdf"], **config.get("output", {})}
    require(not set(output) - {"dpi", "formats", "qc_significance", "report_pdf"}
            and type(output.get("report_pdf", False)) is bool
            and type(output.get("qc_significance", False)) is bool
            and type(output["dpi"]) is int and output["dpi"] > 0
            and isinstance(output["formats"], list) and output["formats"]
            and set(output["formats"]) <= {"png", "pdf", "svg"}, "请检查 output.dpi、formats、report_pdf 和 qc_significance")
    # 仅导出矢量 PDF 图时，浏览器还需要可嵌入页面的预览图。
    if output.get("report_pdf") and not {"png", "svg"}.intersection(output["formats"]):
        output["formats"] = [*output["formats"], "svg"]
    plan["output"] = output
    if mode == "analysis":
        if plan["imputation_benchmark"]:
            require(len(names) == 2 and plan.get("simulation_id"), "配对插补评价需要两条流程和 simulation_id")
        return plan, None
    preset = experiment_options()
    switches = config.get("feature_covariates", {})
    require(isinstance(switches, dict) and set(switches) <= preset["feature_covariates"].keys()
            and all(type(value) is bool for value in switches.values()),
            "feature_covariates 仅支持 PACS3、omicsGMF，值须为布尔值")
    preset["feature_covariates"].update(switches)
    if "rank" in config:
        preset["rank"] = config["rank"]
    preset["pipelines"] = {name: preset["pipelines"][name] for name in names}
    defaults = plan["workflow"]
    if not defaults["normalization"]:
        preset["pipelines"] = {}
    elif not defaults["correction"]:
        preset["pipelines"] = {n: {"normalize": s["normalize"]} for n, s in preset["pipelines"].items()}
    elif not defaults["imputation"]:
        for steps in preset["pipelines"].values():
            steps.pop("impute")
    check_pipelines(preset["pipelines"])
    return plan, preset


def stages(mode, switches, args):
    """先合并显式开关，再检查相邻阶段依赖，避免无意补跑上游。"""
    defaults = {key: mode != "analysis" for key in PROCESSING}
    defaults.update(dict.fromkeys(ANALYSIS, mode != "experiment"))
    require(isinstance(switches, dict) and not switches.keys() - defaults.keys(), "workflow 存在未知阶段")
    explicit = switches.copy()
    defaults.update(switches)
    for key in defaults:
        value = getattr(args, "enable_" + key)
        if value is not None:
            explicit[key] = defaults[key] = value
        require(type(defaults[key]) is bool, f"workflow.{key} 应为布尔值")
    if args.only:
        require(mode == "analysis", "--only 仅用于已有结果分析")
        defaults.update({key: key == args.only for key in ANALYSIS})
    if mode == "analysis":
        require(not any(defaults[k] for k in PROCESSING), "analysis 禁止启用拟合阶段")
        return defaults
    if mode == "experiment":
        require(not any(defaults[k] for k in ANALYSIS), "仅运行算法时不能开启分析，请使用 experiment+analysis")
    require(defaults["quality_control"], "实验需要质量筛选输入，复用结果请使用 analysis")
    for i, key in enumerate(PROCESSING[1:], 1):
        if not defaults[key]:
            for later in PROCESSING[i+1:]:
                require(not explicit.get(later),
                        f"{later} 依赖 {key}")
                defaults[later] = False
            break
    return defaults


def discover(output, plan, selected):
    """只接受指定编号的结果清单，不依赖输入目录或最新运行指针。"""
    root = output / plan["source"]
    run_id = plan["run_id"]
    runs = {p.parent.parent.name: p.parent for p in sorted(root.glob(f"*/{run_id}/results.json"))}
    require(runs, f"{root} 找不到运行 {run_id} 的 results.json")
    names = selected or list(runs)
    require(set(names) <= runs.keys(), f"缺少数据集结果 {set(names) - runs.keys()}")
    for name in names:
        run = runs[name]
        manifest = json.loads((run / "results.json").read_text(encoding="utf8"))
        actual = json.loads((run / "config.json").read_text(encoding="utf8"))["options"]["pipelines"]
        require(manifest["dataset"] == name and manifest["run"] == run_id, f"{run} 清单标识不一致")
        require(manifest["pipelines"] == actual, f"{run} 流程与快照不一致")
        require((not actual and not plan["imputation_benchmark"]) or set(plan["pipelines"]) <= actual.keys(),
                f"{run} 缺少所选流程")
        check_pipelines(actual)
    return [runs[name] for name in names]


def verify_simulation(run, sim, config):
    """核对同一批实验的输入、设计与算法参数，防止混用相邻运行。"""
    snapshot = json.loads((sim / "config.json").read_text(encoding="utf8"))
    require(config["data"] == snapshot["data"], f"{sim} 数据声明不同")
    for key in ("rank", "seed"):
        require(config["options"][key] == snapshot["options"][key], f"{sim} 的 {key} 不一致")
    for key in ("protein", "metadata", "help", "features"):
        file = f"data/{key}.csv"
        require((run / file).read_bytes() == (sim / file).read_bytes(), f"模拟与常规输入不同：{file}")


def analyze(run, plan, report):
    """各步骤仅消费已发布文件，不隐式运行上游模块。"""
    enabled = plan["workflow"]
    config = json.loads((run / "config.json").read_text(encoding="utf8"))
    methods = plan["pipelines"] if config["options"]["pipelines"] else []
    sim_id = plan.get("simulation_id") if plan["imputation_benchmark"] else None
    dest = report / "paper" / plan["source"] / run.name / run.parent.name / ("-".join(methods) or "Raw") / (sim_id or "observed")
    dest.mkdir(parents=True, exist_ok=True)
    print(run.parent.name, dest, flush=True)
    if enabled["metrics"]:
        from metrics.run_metrics import observed, benchmark

        if sim_id:
            sim = run.parent / "imputation" / sim_id
            verify_simulation(run, sim, config)
        observed(run, methods, dest, config)
        if sim_id:
            benchmark(sim, dest)
    if enabled["statistics"]:
        from metrics.run_metrics import statistics

        statistics(dest, bool(sim_id))
    if enabled["figures"]:
        from visualization.run_figures import render

        render(dest, plan["output"], bool(sim_id))
    if enabled["report"]:
        from reporting.run_report import generate

        generate(dest, run, plan)
    return dest
