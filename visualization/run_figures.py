"""按输出配置读取已发布的指标表并导出图件。"""
import pandas as pd
from matplotlib import rc_context

from .volcano import volcano_plot
from .comparison_plots import imputation_plot, pca_plot, qc_plot, stage_cv_plot
from .Distribution_plotting import normalization_panel


def render(dest, output, simulation):
    """生成可用于论文排版的图件，显著性只读取已有检验表。"""
    def publish(fig, name):
        """同一画布导出所有配置格式。"""
        for fmt in output["formats"]:
            fig.savefig(dest / f"{name}.{fmt}", dpi=output["dpi"])
        fig.clear()

    with rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "grid.color": "#E8EDF0", "axes.edgecolor": "#454D55",
                     "axes.titleweight": "bold", "pdf.fonttype": 42, "svg.fonttype": "none"}):
        tests = pd.read_csv(dest / "tests.csv") if output.get("qc_significance", False) else None
        publish(qc_plot(pd.read_csv(dest / "qc_cv.csv", index_col=0), tests), "qc_cv")
        if (dest / "normalization_cv.csv").is_file():
            values = pd.read_csv(dest / "normalization_cv.csv", index_col=0)
            publish(qc_plot(values, normalization=True), "normalization_cv")
        for name, plot in (("normalization_density", normalization_panel), ("stage_cv", stage_cv_plot)):
            path = dest / f"{name}.csv"
            if path.is_file():
                publish(plot(pd.read_csv(path)), name)
        points = pd.read_csv(dest / "pca.csv")
        for key in ("plate", "biological_group"):
            if key in points and points[key].nunique() > 1:
                publish(pca_plot(points, key), "pca_" + key)
        summary = dest / "volcano_summary.csv"
        if "biological_group" in points and summary.is_file() and not pd.read_csv(summary).empty:
            data = pd.read_csv(dest / "differential.csv", keep_default_na=False)
            for contrast, frame in data.groupby("contrast"):
                publish(volcano_plot(frame), f"volcano_{contrast:02d}")
        if simulation:
            publish(imputation_plot(pd.read_csv(dest / "scatter.csv"), pd.read_csv(dest / "imputation.csv")),
                    "imputation")
