"""按需绘制独立阶段质量图。"""
from .PCA_plotting import plot_pca
from .Box_plotting import plot_qa_box_int_and_number
from .CV_plotting import plot_cv_violin
from .Distribution_plotting import plot_distribution
from .Completeness_plotting import plot_overall_completeness, plot_completeness_vs_abundance_scatter


def render_stage(y, meta, initial, folder, plots, scores, details):
    """使用已有指标和得分绘制选定的阶段图。"""
    functions = {
        "pca": plot_pca,
        "box": plot_qa_box_int_and_number,
        "cv": plot_cv_violin,
        "distribution": plot_distribution,
        "completeness": plot_overall_completeness,
        "abundance": plot_completeness_vs_abundance_scatter,
    }
    details["figures"] = []
    for name in dict.fromkeys(plots):
        if name not in functions:
            raise ValueError(f"未知质量图 {name}，可选项为 {list(functions)}")
        if name == "pca" and scores is None:
            details["pca_skip"] = "矩阵无变异，跳过 PCA"
            continue
        matrix = y.where(initial.notna()) if name == "cv" else y
        kwargs = {"fitted": (scores, details["variance_pct"])} if name == "pca" else {}
        path = folder / f"{name}.png"
        functions[name](matrix, meta, outfile=path, **kwargs)
        details["figures"].append(path.name)
