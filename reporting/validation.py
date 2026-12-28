"""锁定各数据集独立验收口径，比较真实数据和新掩码上的配对效应。"""
from pathlib import Path
import json
import zipfile

import numpy as np
import pandas as pd

from data.simulation import inputs
from metrics.factorial import acceptance
from metrics.paired_significance import observed_tests, simulated_tests, adjust_tests
from visualization.significance_plotting import plot_effects
from metrics.scoring import structure, summarize
from simulation.sim_imputation import read_mask
from models.pacs.coverage import coverage_offset
from verification.results import check
from .factorial import score_case
from .integrated import embed, mask_overlap, pca_plot
from .research import table, stage_summary
from .summary import load


def real_results(run, root, fixed, previous, folder):
    """验证实际输入与阶段一致，比较同一蛋白集中的变化并检查可识别性。

    Args:
        run: PACS3 与 omicsGMF 常规运行。
        root: 新掩码实验目录。
        fixed: 固定权重消融目录，重复测量时不读取。
        previous: 上一版留档的校正结果目录。
        folder: 表格输出目录。
    """
    y, meta, _, _, cfg = inputs(root)
    data = cfg["data"]
    study = meta.role.eq("study")
    reduced = not data["repeat"]
    for source in ([run, fixed] if reduced else [run]):
        check(source)
        for name in ("metadata", "protein", "help", "features"):
            key = f"data/{name}.csv"
            if (source / key).read_bytes() != (root / key).read_bytes():
                raise ValueError(f"输入不一致 {key}")
        settings = json.loads((source / "config.json").read_text(encoding="utf8"))
        if settings["data"] != data or any(settings["options"][k] != cfg["options"][k] for k in ("rank", "seed")):
            raise ValueError("数据声明、秩或种子不一致")
    frames = {"Raw": y, "Refined": pd.read_csv(previous / "corrected.csv", index_col=0)}
    for arm in ("PACS3", "omicsGMF"):
        frames[arm] = pd.read_csv(run / arm / "corrected.csv", index_col=0)
    if not frames["Refined"].isna().equals(y.isna()):
        raise ValueError("上一版与本轮观测不匹配")
    rows = []
    if reduced:
        frames["Fixed3"] = pd.read_csv(fixed / "Fixed3/corrected.csv", index_col=0)
        for arm, source in (("Fixed3", fixed), ("PACS3", run)):
            native = source / arm / "pacs/fit/primary"
            info = pd.read_csv(native / "separation.csv", index_col=0).iloc[0].to_dict()
            weights = pd.read_csv(native / "penalties.csv", index_col=0)
            if arm == "Fixed3" and not weights.qc_weight.eq(16).all():
                raise ValueError("固定权重消融异常")
            info["median_weight"] = weights.qc_weight.median()
            # 从最终结果加回检出率和板投影，重新计算仅有检出率校正的对照。
            component = pd.read_csv(native / "plate_component.csv", index_col=0)
            group = meta.loc[study, "biological_group"]
            np.testing.assert_allclose(component.groupby(group).mean(), 0., atol=1e-8)
            before = frames[arm].loc[study] + pd.read_csv(native / "coverage_offsets.csv", index_col=0)
            before.loc[:, component.columns] += component
            before -= coverage_offset(before, meta.loc[study])
            current = frames[arm].loc[study]
            ablation = structure({"before": before, "after": current}, meta.loc[study],
                                 data["has_biogrp"]).set_index("model")
            for stage, values in ablation.iterrows():
                info[stage + "_plate_asw"] = values.plate_asw
                info[stage + "_asw"] = values.asw
            rows.append(dict(model=arm, **info))
        pd.DataFrame(rows).to_csv(folder / "separation.csv", index=False)
    else:
        np.testing.assert_allclose(frames["Refined"], frames["PACS3"], atol=1e-8, rtol=0)
    real = structure(frames, meta, data["has_biogrp"]).set_index("model")
    fields = ["median_qc_cv_pct", "median_study_cv_pct"]
    for name, frame in frames.items():
        metrics = summarize(frame, meta, repeat=data["repeat"])
        for key in fields:
            real.loc[name, key] = metrics[key]
    real.to_csv(folder / "observed.csv")
    obs = real[fields + ["asw", "plate_asw"]].astype(float).T
    tests = observed_tests(frames, meta, data)
    for row in tests.itertuples():
        target = obs.loc[row.metric, ["PACS3", row.reference]].to_numpy()
        if row.metric == "plate_asw":
            target = np.abs(target)
        np.testing.assert_allclose([row.candidate, row.reference_value], target, atol=1e-8)
    return obs, tests


def simulated_results(root, folder):
    """汇总所有成对重新拟合的模型，核对遮蔽计数、检测收缩和覆盖一致性。

    Args:
        root: 模拟根目录。
        folder: 表格输出目录。
    """
    y, meta, _, _, cfg = inputs(root)
    design = pd.read_csv(root / "masks/design.csv")
    expected = {(w, r) for w in (0, .25, .5, .75, 1) for r in range(1, 11)}
    if len(design) != 50 or not design.case.is_unique or set(zip(design.mnar_weight, design.repeat)) != expected:
        raise ValueError("需要五个参数各十轮")
    errors, widths, audits = [], [], []
    for row in design.itertuples():
        codes = read_mask(root / "masks", row.case, y, meta).to_numpy()
        if not np.array_equal(np.bincount(codes.ravel(), minlength=3)[1:], [row.mcar_count, row.mnar_count]):
            raise ValueError(f"{row.case} 掩码计数不符")
        scores, asw = score_case(root, row.case, validation=True)
        if not scores.loc[scores.mechanism.eq("ALL"), "predicted"].eq(scores.common_n.iloc[0]).all():
            raise ValueError(f"{row.case} 的预测支持不一致")
        tags = dict(case=row.case, repeat=row.repeat, mnar_weight=row.mnar_weight)
        with np.load(root / "factorial" / row.case / "PACS3.npz") as saved:
            missing = y.loc[meta.role.eq("study")].mask(codes[meta.role.eq("study").to_numpy()] != 0).isna()
            valid = codes[meta.role.eq("study").to_numpy()][missing.to_numpy()] > 0
            joint = saved["joint"][missing.to_numpy()][valid]
            first = joint - saved["original_conditional"][valid]
            new = joint - saved["conditional"][valid]
            if np.any(new < -1e-9) or np.any(new > first + 1e-9):
                raise ValueError("条件偏移超过原幅度")
            audits.append(dict(**tags, old_shift=np.nanmean(first), new_shift=np.nanmean(new),
                               weight_median=np.median(saved["weight"])))
        errors.append(scores.assign(**tags))
        widths.append(asw.assign(**tags))
        if len(errors) % 10 == 0:
            print(folder.name, len(errors), flush=True)
    quality, structure_scores = pd.concat(errors), pd.concat(widths)
    quality.to_csv(folder / "errors.csv", index=False)
    structure_scores.to_csv(folder / "asw.csv", index=False)
    pd.DataFrame(audits).to_csv(folder / "shifts.csv", index=False)
    design.to_csv(folder / "masks.csv", index=False)
    mask_overlap(root).to_csv(folder / "overlap.csv", index=False)
    paired = quality.loc[quality.mechanism.eq("ALL")].merge(structure_scores, on=[
        "model", "case", "repeat", "mnar_weight"], validate="one_to_one")
    fields = ["mae_common", "plate_asw"] + (["asw"] if cfg["data"]["has_biogrp"] else [])
    if paired[fields].isna().any().any():
        raise ValueError("存在适用但缺失的指标")
    grouped = paired.groupby(["mnar_weight", "model"])[fields + ["coverage"]]
    stats = grouped.agg(["mean", "std", "count"])
    stats.columns = ["_".join(col) for col in stats.columns]
    stats.to_csv(folder / "means_sd.csv")
    sim = grouped.mean()[fields].unstack("model").stack(level=0, future_stack=True)
    tests = paired.loc[paired.model.ne("Unscaled")] if cfg["data"]["repeat"] else paired
    return sim, simulated_tests(tests)


def generate(groups, dest):
    """生成统一离线报告、显著性图和全量 CSV，所有比较统一校正。

    Args:
        groups: 各数据集的常规、模拟、固定权重、上一版校正目录。
        dest: 输出位置。
    """
    dest = Path(dest)
    tables = dest / "tables"
    votes, tests, panels = [], [], {}
    for run, root, fixed, previous in groups:
        name = root.parents[1].name
        folder = tables / name
        folder.mkdir(parents=True, exist_ok=True)
        real, actual = real_results(run, root, fixed, previous, folder)
        sim, simulated = simulated_results(root, folder)
        result, _ = load(run)
        test = pd.concat([actual, simulated], ignore_index=True)
        tests.append(test.assign(dataset=name))
        votes.append(acceptance(real, sim, models=("PACS3", "Refined")).assign(dataset=name))
        panels[name] = (run, result, real, sim)
    if set(panels) != {"dyf", "sc", "wj"} or len(groups) != 3:
        raise ValueError("本轮验收需 DYF、SC、WJ 三个数据集各一组")
    combined = adjust_tests(pd.concat(tests, ignore_index=True))
    combined.to_csv(tables / "significance.csv", index=False)
    all_votes = pd.concat(votes)
    all_votes.to_csv(tables / "votes.csv", index=False)
    rates = all_votes.groupby(["dataset", "model"]).win.agg(["sum", "size", "mean"])
    rates["pass_80"] = rates["mean"].ge(.8)
    rates.to_csv(tables / "rates.csv")
    source = all_votes.groupby(["dataset", "source", "model"]).win.agg(["sum", "size", "mean"])
    source.to_csv(tables / "by_source.csv")
    header = """<!doctype html><html lang="zh"><meta charset=utf-8><title>PACS3 配对验证</title>
    <style>body{font:16px/1.65 system-ui;color:#173b4c;max-width:1300px;margin:3% auto;padding:1em}
    table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:5px;text-align:right;border-bottom:1px solid #dae5e7}
    th{background:#eaf4f3}img{width:100%}h2{border-top:3px solid #127466;padding-top:1em}
    summary{cursor:pointer;color:#17665e;margin:1em 0}details{overflow:auto}</style>
    <h1>PACS3 按数据集验收</h1>
    <p>Refined 为上一版。PACS3 在单次测量中收缩 QC 权重并重新分配与板号重合的信号。Fixed3 仅将权重固定为 16。
    Unscaled 在本轮同一拟合上使用原始 Conditional。重复测量保留上一版联合模型，Unscaled 与 Refined 此时相同。</p>
    <p>每个数据集单独要求 ≥80%。观测项须同时超过 Raw 和 omicsGMF。Raw 为统一筛选后的未校正矩阵，无插补预测。
    模拟仅与 omicsGMF 比较。每档先取十轮均值。CV、MAE 越低越好，生物 ASW 越高越好，板号 ASW 均值越接近零越好。
    平局不计胜。sum 为胜项，size 为可用项，mean 为胜率。</p>
    <p>绿色表示改善，橙色表示退步。双侧配对交换检验，全报告统一 BH 校正。* q &lt; 0.05，** q &lt; 0.01，
    *** q &lt; 0.001，ns 表示证据不足。星号标明差异，含显著退步；胜率不等于显著改善率。</p>
    <p>模拟检验单位为十个配对掩码，反映当前样本对遮蔽随机性的敏感度。真实 QC 先按各方法蛋白均值缩放，再按板交换后重算 CV，
    重复材料 CV 按材料交换。真实 ASW 固定 PCA 后按材料（重复）或板（单次）交换样本轮廓贡献。
    块数 ≤12 时枚举，更多时用 8192 组含原分配的随机交换。已拟合样本间存在依赖，真实检验只作探索。
    新种子不能消除相同低丰度真值的重叠。QC 参与训练，结果不代表独立队列。</p>"""
    sections = [header, table(rates), table(source)]
    for name, (run, result, real, sim) in panels.items():
        folder = tables / name
        sections.append(f"<h2>{name.upper()}</h2>")
        if result["audit"]["helps"]["unstable"]:
            sections.append("<p>重标肽未满足稳定性标准，采用回退阈值。</p>")
        subset = combined.loc[combined.dataset.eq(name)]
        for kind, values, title in [("observed", real, "真实数据"), ("simulated", sim, "遮蔽验证")]:
            rows = subset.loc[subset.source.eq(kind)]
            fig = plot_effects(rows, name.upper() + "  /  " + kind)
            fig.savefig(folder / f"{kind}.png", dpi=160, bbox_inches="tight")
            sections += [f"<h3>{title}</h3>", table(values), embed(fig, title),
                         "<details><summary>展开检验单位、改善量、p 与 q</summary>",
                         rows.to_html(index=False, na_rep="—", float_format=lambda x: f"{x:.5g}"), "</details>"]
        if not result["audit"]["repeat"]:
            sections += ["<h3>板空间重合诊断</h3><p>before、after 为板投影平方和占原始组内拟合信号平方和的比值。"
                         "这是拟合后的约束分解，减少重合不证明生物信号与板效应可唯一识别。相同原始尺度预测保持不变。</p>",
                         table(pd.read_csv(folder / "separation.csv", index_col=0))]
        sections += ["<details><summary>展开 QC、PCA 与差异蛋白</summary>", stage_summary(run, result, folder)]
        for color in (["plate", "biological_group"] if result["audit"]["has_biogrp"] else ["plate"]):
            sections.append(pca_plot(run, result, "corrected", color, ["PACS3", "omicsGMF"]))
        sections.append("</details>")
    (dest / "comparison.html").write_text("".join(sections) + "</html>", encoding="utf8")
    with zipfile.ZipFile(dest / "tables.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in tables.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(tables))
