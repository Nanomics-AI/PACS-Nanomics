import numpy as np
import pandas as pd

from .read_file import read_metadata, read_protein
from .features import make_feature_from_peptide
from .filter import filter_proteins_by_peptide, screen_samples, screen_proteins
from .help import processing_helps
from .help_methods import resolve_method
from .files import require, save, resolve_file


def prepare(folder, cfg, options, out, *, figures=None, diagnostics=None):
    """预处理单个数据集的原始表，产出各算法共用的进样 × 蛋白矩阵。

    依次完成：定位并读取 metadata 与蛋白矩阵 → 按材料/重复声明做一致性校验 →
    可选提取肽段理化特征并按前体筛选蛋白 → 按研究样本最小有效数筛选 →
    可选提取 HELP 并计算对数丰度 → 写出 metadata、protein、features、help 等产物。

    Args:
        folder: 数据集目录，包含 metadata、蛋白/肽段矩阵与 HELP 报告。
        cfg: 该数据集在 data_info.json 中解析后的配置，含各文件名、helps_sheet、
            repeat、has_biogrp 等字段。
        options: 算法参数，含 precursors、min_study、helps，可选 min_proteins。
        out: 输出目录，产物（protein.csv、metadata.csv、features.csv、
            help.csv、audit.json 等）写入此处。
        figures: 工作流指定的 HELP 诊断图目录。
        diagnostics: 由上层按需传入的诊断图输出函数。

    Returns:
        四元组 (pgT, meta, help_log, features)：
        pgT 为进样 × 蛋白的 log2 丰度矩阵；meta 为以 sample_id 为索引的元数据；
        help_log 为对数化 HELP 矩阵（未启用 HELP 时为 None）；
        features 为蛋白组理化协变量（未启用前体筛选时为 None）。
    """
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: resolve_file(folder, cfg[k]) for k in ("metadata", "protein")}
    meta = read_metadata(paths["metadata"])
    if cfg.get("sample_id_hyphen_to_underscore", False):
        meta["original_sample_id"] = meta.index
        meta.index = meta.index.str.replace("-", "_", regex=False)
        require(meta.index.is_unique, "统一分隔符后 sample_id 重复")
    pg = read_protein(paths["protein"], meta)
    audit = dict(
        material="sample_name",
        input_proteins=len(pg),
        repeat=bool(cfg.get("repeat", True)),
        has_biogrp=bool(cfg.get("has_biogrp", True)),
    )
    # repeat=false 时，研究样本的材料（sample_name）不应跨 plate 重复，
    # 否则与「无重复测量」的声明矛盾。
    study_mask = meta.role.eq("study")
    if not audit["repeat"]:
        study_names = meta.loc[study_mask, "material_id"]
        require(study_names.is_unique, "声明无重复测量，但研究样本存在重复材料")
    min_proteins = options.get("min_proteins", 0)
    screen = screen_samples(pg, meta, min_proteins)
    if "original_sample_id" in meta:
        screen["original_sample_id"] = meta.original_sample_id
    screen.to_csv(out / "sample_screen.csv")
    meta = meta.loc[screen.kept]
    pg = pg.loc[:, meta.index]
    audit["sample_filter"] = dict(min_proteins=min_proteins, input_runs=len(screen),
                                  dropped_study=len(screen) - len(meta))
    fraction = options.get("min_study_fraction", 0)
    if fraction:
        # 固定样本集合，保留蛋白筛选前矩阵供 Raw 与 Filtered 对照。
        pg.T.to_csv(out / "raw.csv")
    features = None
    if options["precursors"]:
        paths["peptide"] = resolve_file(folder, cfg["peptide"])
        features = make_feature_from_peptide(pg, paths["peptide"], audit)
        pg = pg.loc[features.index]
    # 肽段水平过滤（参考 omicsGMF 论文流程），按保留肽段筛掉无保留肽段的蛋白。
    if options.get("filter", False) and cfg.get("peptide"):
        paths["peptide"] = resolve_file(folder, cfg["peptide"])
        pg = filter_proteins_by_peptide(pg, paths["peptide"], audit)
    proteins = screen_proteins(pg, meta, options["min_study"], fraction, audit["has_biogrp"])
    if fraction:
        proteins.to_csv(out / "protein_screen.csv")
    audit["protein_filter"] = dict(min_study=options["min_study"], min_study_fraction=fraction,
                                   by_group=bool(fraction and audit["has_biogrp"]),
                                   candidates=len(pg), retained=int(proteins.kept.sum()))
    pg = pg.loc[proteins.kept]
    require(not pg.empty, "蛋白筛选后为空")
    if features is not None:
        features = features.loc[pg.index]
        features.to_csv(out / "features.csv")
    help_log = None
    if options["helps"]:
        paths["helps"] = resolve_file(folder, cfg["helps"])
        name, specs = resolve_method(options["helps"])
        heavy = processing_helps(paths["helps"], cfg.get("helps_sheet"), meta, *specs)
        audit["helps"] = heavy.attrs["HELP_extraction"]
        pd.DataFrame(heavy.attrs["screen"]).to_csv(out / "HELP_screen.csv", index=False)
        # 原始 HELPS 为重标肽段 × 进样，按进样编号对齐后转为模型共用方向。
        require(heavy.columns.is_unique and set(heavy.columns) == set(meta.index),
                "HELPS 列必须与样本编号一一对应")
        help_log = np.log2(heavy.loc[:, meta.index].T)
        help_log.to_csv(out / "help.csv")
        # 产出 HELP 前处理诊断图（相对强度热图 + 逐肽段 QC CV）。
        if diagnostics is not None and options.get("plot", True):
            diagnostics(figures, name, heavy, meta, specs[0], plot=True)
    audit.update(
        files={k: v.name for k, v in paths.items()},
        proteins=len(pg),
        runs=len(meta),
        study=int(meta.role.eq("study").sum()),
        missing=int(pg.isna().sum().sum()),
    )
    save(out / "audit.json", audit)
    meta.to_csv(out / "metadata.csv")
    pg.T.to_csv(out / "protein.csv")
    return pg.T, meta, help_log, features
