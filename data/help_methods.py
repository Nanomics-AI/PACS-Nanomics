from dataclasses import dataclass


@dataclass(frozen=True)
class HelpFilter:
    """配置 HELP 筛选条件。

    Args:
        check_quality: 默认开启。关闭时仍执行基础筛选，跳过完整数量和 QC CV 检查。
        thresholds: 依次尝试的最少扫描点数，默认先用 8 点，未达标时回退到 7 点。
        min_transitions: 每条记录所需的最少共有离子对数，默认 2。
        min_complete: 所有进样均有有效 AUC 的 HELP 最少条数，默认 5。
        max_qc_cv: 至少一条完整 HELP 的 QC CV 需低于或等于此百分比，默认 15。
    """
    check_quality: bool = True
    thresholds: tuple[int, ...] = (8, 7)
    min_transitions: int = 2
    min_complete: int = 5
    max_qc_cv: float = 15.0

    def __post_init__(self):
        if not self.thresholds or min(self.thresholds) < 1 or self.min_transitions < 1:
            raise ValueError("Invalid HELP thresholds")


# 每个方法独立命名
# 基础筛选阶段的 CV 仅用于判断是否回退。
# p8 固定 8 点，仅执行基础筛选
# p8_7满足全样本完整 HELP ≥ 5 条且至少一条 QC CV ≤ 15%
HELPS_FILTER_METHODS = {
    "p8": HelpFilter(
        thresholds=(8,), min_transitions=2, check_quality=False
    ),
    "p8_7": HelpFilter(
        thresholds=(8, 7), min_transitions=2, min_complete=5, max_qc_cv=15.0
    ),
}


@dataclass(frozen=True)
class HelpCompleteness:
    """配置 HELP 在全部进样中的完整性要求。

    Args:
        complete_only: 默认 True，要求所有进样均有有效 AUC。
            设为 False 时至少一次有效即可保留，缺失值仍为空。
    """
    complete_only: bool = True


HELPS_COMPLETENESS_METHODS = {
    "complete": HelpCompleteness(),
    "partial": HelpCompleteness(complete_only=False),
}


@dataclass(frozen=True)
class HelpSelection:
    """完整性筛选后的 QC 优选规则，仅使用 HELP 线性 AUC。

    Args:
        max_qc_cv: QC CV 百分比上限，含边界。None 表示不设上限。保留cv≤max_qc_cv的QC
        top_n: 按 QC CV 升序最多保留的条数。两项均为空时保留全部候选。
    """
    max_qc_cv: float | None = None
    top_n: int | None = None

    def __post_init__(self):
        if self.top_n is not None and self.top_n < 1:
            raise ValueError("top_n 必须为正整数")
        if self.max_qc_cv is not None and self.top_n is not None:
            raise ValueError("CV 上限与排名策略只能选用一种")


HELPS_SELECT_METHODS = {
    "all": HelpSelection(),
    "cv10": HelpSelection(max_qc_cv=10),
    "cv15": HelpSelection(max_qc_cv=15),
    "cv_top5": HelpSelection(top_n=5),
    "cv_top10": HelpSelection(top_n=10),
}

AXES = {
    "filter": HELPS_FILTER_METHODS,
    "completeness": HELPS_COMPLETENESS_METHODS,
    "selection": HELPS_SELECT_METHODS,
}


def method_grid(axes):
    """生成组合名称和标签，不拆分带有下划线的方法名。

    Args:
        axes: 依次包含基础质量、完整性、优选方法名的三个可迭代对象。
    """
    from itertools import product
    return {"_".join(parts): dict(zip(AXES, parts)) for parts in product(*axes)}


METHODS = {
    name: tuple(AXES[key][value] for key, value in labels.items())
    for name, labels in method_grid(AXES.values()).items()
}


DEFAULT_METHOD = "p8_7_complete_all"
DEFAULT_FILTER, DEFAULT_COMPLETENESS, DEFAULT_SELECTION = METHODS[DEFAULT_METHOD]


def resolve_method(name):
    """统一解析完整组合名和旧版简写。

    Args:
        name: 前处理方法名，例如 complete、p8_partial 或 p8_partial_cv15。

    Returns:
        标准组合名及其筛选、完整性、优选配置。
    """
    if name in ("complete", "partial"):
        name = f"p8_7_{name}"
    if name.endswith(("_complete", "_partial")):
        name += "_all"
    if name not in METHODS:
        raise ValueError(f"未知 HELP 前处理方法：{name}")
    return name, METHODS[name]
