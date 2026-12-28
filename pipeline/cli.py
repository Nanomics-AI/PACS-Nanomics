"""PACS 算法与分析的统一命令行参数。"""
import argparse
import os
from pathlib import Path
import sys

from . import workflow

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    """解析运行、模拟和独立复核参数。

    Args:
        argv: 传入参数列表供测试或其他 Python 程序调用，默认读取命令行。
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--workflow", choices=["normalization", "ablation", "correction", "full"],
                       help="归一化对比、HELPS 消融及留板验证、截至校正的对比或完整流程")
    tasks.add_argument("--prepare-only", action="store_true", help="只运行前处理和质量统计")
    tasks.add_argument("--refine-report", action="append", type=Path, nargs=2, metavar=("RUN", "SIM"),
                       help="按测量设计复用双项版拟合，评估单次测量 Study 检出率校正")
    tasks.add_argument("--validation-report", action="append", type=Path, nargs=4,
                       metavar=("RUN", "SIM", "FIXED", "PREVIOUS"),
                       help="第三版真实、模拟、固定权重和上一版目录，每数据集一组，重复测量忽略固定权重目录")
    tasks.add_argument("--factorial-report", action="append", type=Path, nargs=2, metavar=("RUN", "SIM"),
                       help="核对两因素消融和所有配对掩码，按重复及单次测量汇总 80%% 验收")
    tasks.add_argument("--validate-fixed", type=Path, metavar="SIM", help="在同一批单次测量掩码上拟合固定 QC 权重对照")
    tasks.add_argument("--validate-pacs", type=Path, metavar="SIM", help="研究版与上一版在相同参考掩码上配对拟合")
    tasks.add_argument("--factorial", type=Path, metavar="SIM", help="在已有模拟掩码上运行 HELPS × QC 权重消融，可续算")
    tasks.add_argument("--imputation", action="store_true", help="按验证设计单独运行模拟插补实验")
    tasks.add_argument("--resume-simulation", nargs="+", type=Path, help="按已有掩码续跑自动选秩配对实验")
    tasks.add_argument("--verify", type=Path, nargs="+", metavar="RUN", help="复核普通或插补运行目录")
    tasks.add_argument("--report", type=Path, metavar="RUN", help="从普通或插补运行目录重建报告")
    tasks.add_argument("--comparison", action="append", nargs=2, type=Path, metavar=("RUN", "SIM"),
                       help="合并同一数据集的常规结果与模拟结果，可重复传入多组目录")
    tasks.add_argument("--research-report", action="append", nargs=3, type=Path,
                       metavar=("ABLATION", "RUN", "SIM"), help="合并归一化消融、常规流程和模拟，可重复传入")
    tasks.add_argument("--benchmark", type=Path, nargs="+", metavar="RUN", help="比较指定的常规运行")
    parser.add_argument("--dest", type=Path, help="重建报告或比较表的保存目录")
    inputs = parser.add_argument_group("数据与算法")
    inputs.add_argument("--config", type=Path, help="选择工作流 YAML，默认按 --mode 选择，未指定时使用 analysis.yaml")
    inputs.add_argument("--dataset", nargs="+", help="数据集名称，默认选择清单中所有有效项")
    inputs.add_argument("--input-dir", type=Path, default=os.getenv("PACS_INPUT") or ROOT / "input", help="输入目录，默认 PACS_INPUT 或项目 input")
    inputs.add_argument("--output-dir", type=Path, default=os.getenv("PACS_OUTPUT") or ROOT / "output", help="结果目录，默认 PACS_OUTPUT 或项目 output")
    flow = parser.add_argument_group("精简工作流")
    flow.add_argument("--mode", choices=workflow.MODES, help="已有结果分析、仅算法或算法后分析")
    flow.add_argument("--source", help="结果根目录下的实验系列")
    flow.add_argument("--run-id", help="已有常规实验编号")
    flow.add_argument("--simulation-id", help="已有模拟实验编号")
    flow.add_argument("--pipelines", nargs="+", choices=["PACS3", "omicsGMF"], help="选择预设流程")
    flow.add_argument("--only", choices=workflow.ANALYSIS, help="仅执行指定分析阶段")
    flow.add_argument("--imputation-benchmark", action=argparse.BooleanOptionalAction, help="复核已有模拟预测")
    for key in workflow.PROCESSING + workflow.ANALYSIS:
        flag = key.replace("_", "-")
        flow.add_argument("--enable-" + flag, dest="enable_" + key, action="store_true",
                          default=None, help=f"开启 {key} 阶段")
        flow.add_argument("--no-" + flag, dest="enable_" + key, action="store_false",
                          default=None, help=f"关闭 {key} 阶段")
    inputs.add_argument("--report-dir", type=Path, default=os.getenv("PACS_REPORT") or ROOT / "report",
                        help="分析与报告根目录，默认 PACS_REPORT 或项目 report")
    inputs.add_argument("--seed", type=int, help="覆盖算法随机种子")
    inputs.add_argument("--rank", type=lambda value: value if value == "auto" else int(value),
                        help="默认 auto 由各方法独立选秩，正整数仅用于固定秩复现")
    inputs.add_argument("--min-study-fraction", type=float, help="最低 Study 检出比例 0 到 1，任一真实组达标即可，无分组按整体，默认关闭")
    inputs.add_argument("--min-study", type=int, help="覆盖最少研究进样数")
    inputs.add_argument("--min-proteins", type=int, help="研究进样最低检出蛋白组数，默认 0，始终保留 QC")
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
    sim.add_argument("--workers", type=int, help="模拟并发轮数，默认 1，同轮算法共享掩码")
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
    if args.config is None:
        args.config = ROOT / "config" / f"{args.mode or 'analysis'}.yaml"
    if args.dest and not (args.report or args.benchmark or args.comparison or args.research_report or args.factorial_report or args.refine_report or args.validation_report):
        parser.error("--dest 仅用于 --report、--benchmark、--comparison、--research-report、--factorial-report、--refine-report 或 --validation-report")
    if args.gmf_wsl and sys.platform != "win32":
        parser.error("--gmf-wsl 仅适用于 Windows，在本机直接使用 --rscript")
    if args.resume_simulation:
        if args.masks_only or args.cases or any(getattr(args, key) is not None for key in
                ("mistot", "mnar", "repeats", "simulation_seed", "protein_limit", "rank", "seed")):
            parser.error("续跑使用已保存的掩码和算法参数，不能改变模拟设计或选秩设置")
        if args.workers is not None and args.workers < 1:
            parser.error("并发数至少为 1")
    if not args.imputation and not args.resume_simulation and not args.factorial and not args.validate_pacs and not args.validate_fixed and (args.masks_only or args.cases or any(
            getattr(args, key) is not None for key in
            ("mistot", "mnar", "repeats", "workers", "simulation_seed", "protein_limit"))):
        parser.error("模拟参数需要配合 --imputation")
    return args


def executable(value):
    """显式路径转为绝对路径，单独程序名留给系统查找。"""
    if value and ("/" in value or "\\" in value):
        return str(Path(value).expanduser().absolute())
    return value
