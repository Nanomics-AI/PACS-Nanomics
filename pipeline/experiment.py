"""从数据清单和实验配置启动筛选、算法、指标和报告。"""
import json
from pathlib import Path

import pandas as pd

from data.files import require, resolve_file, save
from data.prepare import prepare
from visualization.help_plot import export_diagnostics
from visualization.Distribution_plotting import plot_normalization_comparison
from metrics.native import diagnostics
from pipeline.stage import evaluate
from metrics.results_log import save_table
from models.stages import HELPS_METHODS, execute, parse_steps
from reporting.summary import generate

LABELS = {"filtered": "筛选后的 log2 丰度", "normalized": "归一化观测值",
          "corrected": "校正后的观测值", "imputed": "仅填补研究样本的缺失值"}


def analysis_meta(meta, cfg):
    """只修改建模副本，缺少生物分组时仅向模型传递进样角色。

    Args:
        meta: 原始元数据，保留用户的 group 和 sample_name。
        cfg: 数据集声明，has_biogrp 为假时禁止使用生物分组。
    """
    result = meta.copy() if cfg.get("has_biogrp", True) else meta.assign(biological_group=meta.role)
    result.attrs["repeat"] = cfg.get("repeat", True)
    return result


def run_dataset(folder, cfg, options, output, report, run_id, *, matrices_only=False):
    """一次预处理后，各流程分别从同一矩阵开始。

    Args:
        folder: 当前输入目录。
        cfg: 经 load_info 校验的数据集声明。
        options: YAML 算法配置。
        output: 完整结果根目录。
        report: 精简报告根目录。
        run_id: 本次运行标识。
        matrices_only: 精简工作流将评价和报告留给独立阶段执行。
    """
    root = output / folder.name
    out = root / run_id
    out.mkdir(parents=True)
    print(folder.name, out, flush=True)
    save(out / "config.json", dict(data=cfg, options=options))
    dest = report / folder.name / run_id
    y, raw_meta, helps, features = prepare(folder, cfg, options, out / "data",
                                         figures=dest / "data/figures", diagnostics=export_diagnostics)
    meta = analysis_meta(raw_meta, cfg)
    tables = y, meta, helps, features
    metrics, analyses, native = {}, {}, {}
    files = {"config.json": "运行配置",
             "data/protein.csv": LABELS["filtered"], "data/metadata.csv": "原始进样与材料映射",
             "data/audit.json": "筛选审计"}
    for name, label in [("raw", "筛选前 log2 蛋白矩阵"), ("protein_screen", "蛋白检出率筛选"),
                        ("features", "蛋白协变量"), ("help", "log2 HELP"),
                        ("sample_screen", "进样蛋白检出数和保留标记"), ("HELP_screen", "HELP 筛选明细")]:
        if (out / "data" / (name + ".csv")).exists():
            files[f"data/{name}.csv"] = label
    plots = options.get("quality_plots", {})
    if not matrices_only:
        metrics["filtered"], analyses["filtered"] = evaluate(
            y, meta, cfg, y, dest / "analysis/filtered", plots=plots.get("filtered", ()))
    if options.get("validate_plates"):
        from metrics.plate_validation import validate_plates
        methods = dict.fromkeys(parse_steps(steps)[0] for steps in options["pipelines"].values())
        folder_cv = dest / "plate_validation"
        folder_cv.mkdir(parents=True, exist_ok=True)
        validate_plates(y, meta, helps, [m for m in methods if m in HELPS_METHODS],
                        options["seed"], folder_cv)
    distributions = {"Raw": y}
    for name, steps in options["pipelines"].items():
        print(folder.name, name, steps, flush=True)
        previous = y
        for stage, matrix in execute(tables, steps, options, out / name):
            if not matrices_only and stage == "normalized" and options.get("compare_distributions"):
                method = parse_steps(steps)[0]
                distributions["HELPS" if method == "normalization-only" else method] = matrix
            key = f"{name}/{stage}"
            matrix.to_csv(out / (key + ".csv"))
            files[key + ".csv"] = LABELS[stage]
            if matrices_only:
                continue
            metrics[key], analyses[key] = evaluate(
                matrix, meta, cfg, y, dest / "analysis" / key,
                before=previous if stage == "imputed" else None, plots=plots.get(stage, ()))
            previous = matrix
        if not matrices_only:
            native[name] = diagnostics(out / name, y, meta, cfg.get("repeat", True))
        for work in (out / name).iterdir():
            if work.is_dir():
                files[work.relative_to(out).as_posix() + "/"] = "模型输入、日志与原生结果"
    if len(distributions) > 1:
        relative = "analysis/filtered/normalization_comparison.png"
        plot_normalization_comparison(distributions, meta, dest / relative)
        analyses["filtered"].setdefault("figures", []).append(Path(relative).name)
    if not matrices_only:
        summary = pd.DataFrame.from_dict(metrics, orient="index").rename_axis("stage")
        save_table(summary, dest / "metrics.csv", index=True)
    result = dict(dataset=folder.name, run=run_id, files=files, metrics=metrics,
                  analyses=analyses, native=native, pipelines=options["pipelines"],
                  audit=json.loads((out / "data/audit.json").read_text(encoding="utf8")),
                  pacs={k: v["status"] for k, v in native.items() if "status" in v})
    if not matrices_only:
        result["analysis_dir"] = str(dest.resolve())
    save(out / "results.json", result)
    if not matrices_only:
        generate(out / "results.json", dest)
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
        if norm in (*HELPS_METHODS, "pacs"):
            require(options["helps"], "PACS 需要配置 HELP 筛选")
        if correct in ("joint-normalization", "omicsGMF") or impute == "omicsGMF":
            rank = options.get("rank")
            require(rank == "auto" or (type(rank) is int and rank > 0), "rank 需为 auto 或正整数")


def select_stages(options, args):
    """将独立归一化和截断流程的选择应用到本次实验。"""
    if args.prepare_only:
        options["pipelines"] = {}
    elif args.workflow in ("normalization", "ablation"):
        options["pipelines"] = {
            "CenterMedian": {"normalize": "center-median"},
            "CenterMean": {"normalize": "center-mean"},
            "Quantile": {"normalize": "quantile"},
            "HELPS": {"normalize": "normalization-only"},
        }
        options["compare_distributions"] = True
        if args.workflow == "ablation":
            # 保持旧归一化入口不变，研究版额外启用外层留板验证。
            options["validate_plates"] = True
            options["pipelines"].update({
                "Soft": {"normalize": "helps-soft"},
                "Weighted": {"normalize": "helps-weighted"},
                "Adaptive": {"normalize": "helps-adaptive"},
            })
    elif args.workflow == "correction":
        for name, steps in options["pipelines"].items():
            norm, correction, _ = parse_steps(steps)
            options["pipelines"][name] = dict(normalize=norm, correct=correction)
            for key in ("research", "qc_policy"):
                if isinstance(steps, dict) and key in steps:
                    options["pipelines"][name][key] = steps[key]
    if args.workflow in ("correction", "full"):
        options["compare_distributions"] = True
