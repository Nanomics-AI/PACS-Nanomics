# PACS3 与 omicsGMF

在项目根目录使用 `main.py`。无参数时只分析已有结果。三个配置共享 [算法预设](models/presets.py)，每次运行的配置见 `config.json`，自动选出的秩见各方法的 `rank_selection.csv`。

| 命令 | 功能 |
|---|---|
| `python main.py --config config/experiment.yaml` | 运行算法，写入新编号的矩阵和模型结果 |
| `python main.py --config config/analysis.yaml` | 只读现有常规与模拟结果，计算指标、检验、绘图并生成报告 |
| `python main.py --config config/experiment+analysis.yaml` | 运行算法，随后分析本次新结果。默认不生成掩码、不混用历史模拟预测 |

也可直接使用 `--mode experiment`、`--mode analysis` 或 `--mode experiment+analysis`。显式 CLI 参数覆盖 YAML。使用 `python main.py --help` 查看参数。

## 自动选秩

新实验默认 `rank: auto`。PACS3 和 omicsGMF 分别在可行的 1、2、4、8 中选秩，随后在本次全部可见数据上重新拟合。两种方法的秩可以不同。模拟插补按每次外层遮蔽后的输入重新选择。只做归一化时无需选秩。可在实验 YAML 中指定 `rank` 或用 `--rank auto` 覆盖。复现旧版固定秩实验可显式传入 `--rank 2`。分析模式沿用原快照。

- PACS3 在 Study 观测中进行随机和低丰度两次内部遮蔽，以原始 log2 尺度的平均 RMSE 最小为准。记录位于 `PACS3/pacs/fit/primary/rank_selection.csv`。
- omicsGMF 在本轮中位数归一化后的支持矩阵上调用 `calculateCVGMF`，按两次独立初始化的随机划分取平均 MSE 最小值。记录位于 `omicsGMF/omicsGMF/rank_selection.csv`。包输出的 train、test 是名义划分量。

平分时取较小秩。PACS3 在内部训练或全量拟合未收敛时记录 `failure`，按验证误差升序选择首个收敛模型。若均失败则报错。两种内部误差只用于各自选秩，方法比较仍以共同观测位置或外层遮蔽为准。旧运行的分析不会触发重拟合。

## 完整模拟与断点续跑

先用 `python main.py --mode experiment --imputation --masks-only` 生成模拟快照。已有双方法自动选秩快照时，可以直接运行 `python main.py --mode experiment --resume-simulation <模拟目录> --workers 4`。模拟目录应包含 config.json、data 和 masks。可指定多个目录，并用 `--pipelines PACS3` 或 `--pipelines omicsGMF` 分别安排计算资源。使用 WSL 时还需传入原有的 R 运行参数。

每轮使用相同外层掩码。完整发布的预测经输入指纹检查后复用，待完成的轮次继续拟合。分析模式导出 imputation_ranks.csv，逐轮记录两种方法的秩。逐阶段 CV 图的点为中位数，误差线为第 25 至第 75 百分位。QC 以蛋白为单位，Study 以跨板重复材料为单位，统计时排除新插补位置。

## 常用操作

```powershell
python main.py --dataset dyf --only figures
python main.py --only report
python main.py --source validation --no-imputation-benchmark --run-id 20261226_143920_213338
python main.py --verify output/validation/dyf/20261226_143920_213338
```

只运行单个分析步骤时需已有上游表格。切换常规运行时，请指定匹配的 `--simulation-id`，或用 `--no-imputation-benchmark` 跳过配对插补评价。阶段开关使用 `--no-figures`、`--enable-figures` 等形式。单独重绘不会调用模型。

## 目录选择

命令行目录优先于环境变量，环境变量为空时使用项目根目录下的默认目录。

| CLI | 环境变量 | 默认目录 | 用途 |
|---|---|---|---|
| `--input-dir` | `PACS_INPUT` | `input/` | 实验按 `data_info.json` 注册数据集 |
| `--output-dir` | `PACS_OUTPUT` | `output/` | 常规运行、模型快照及模拟预测 |
| `--report-dir` | `PACS_REPORT` | `report/` | 分析表、统计检验、图件、HTML |

分析模式根据 `<source>/<数据集>/<run_id>/results.json` 发现数据集。默认分析全部匹配项，`--dataset` 可指定子集。报告在 `report/paper/<source>/<run_id>/<数据集>/<方法组合>/<模拟编号或 observed>/index.html`，离线使用时请复制所在目录。

分析和联合模式的示例配置启用 `output.report_pdf: true`。报告阶段使用本机 Chrome、Edge 或 Chromium 将同一份 HTML 打印为 `PACS_Analysis_Report.pdf`，可以单独分发。首页列出项目概览，后续按算法、阶段变化、归一化、QC、PCA、可选模拟插补和检验结果组织。关闭此选项只生成 HTML，单张图片的格式仍由 `output.formats` 控制。仅请求 PDF 图片时，整份报告另需 SVG 预览图。已有表格和预览图时可运行 `python main.py --only report` 重新排版。

QC 箱线图纵轴使用 CV 比例，0.1 对应统计表的 10%。默认不显示检验标注，可在 YAML 的 `output` 下添加 `qc_significance: true` 并提供 `tests.csv`。

## 运行环境

Python 3.10 或以上，安装 `requirements.txt` 中的依赖。本项目依赖放在 conda 环境 **`Proteomics`** 中（`~/anaconda3/envs/Proteomics/python.exe`）。

- **PACS**：默认用当前 Python 启动子进程。
- **omicsGMF**：用系统 PATH 中的 `Rscript` 运行 `fit.R`；完整拟合需要 R 中的 omicsGMF 和 SummarizedExperiment。
- **遮蔽模拟**：用 R 运行 `simulate.R`。
- 仅做前处理、复核已有结果或重建报告时**无需启动 R**。

通过 `--pacs-python`、`--rscript`、`--mask-rscript`、`--gmf-library` 指定解释器和 R 库。使用 WSL 时增加 `--gmf-wsl` 并提供 Linux 库路径。

## 数据语义

- `sample_name` 标识材料；`group == "QC"` 属于校准进样。`has_biogrp` 为 `false` 表示研究样本生物分组未知，原表照常归档，模型副本只传递进样角色，PACS 固定接口中的 `biological_group` 此时仅为角色占位。R 设计表不含生物组效应。PCA 显示板号和角色，跳过生物组差异检验。
- `repeat` 独立控制跨板重复。设为 `false` 时不计算研究样本重复 CV；设为 `true` 时将相同材料同一板的技术进样按 log2 均值合并，再对该材料各板都有观测的蛋白在线性尺度计算样本 CV（先取每个材料的蛋白中位数，再取材料中位数），至少要有两块板。QC CV 用所有 QC 均有观测的蛋白。CV 保留原始观测掩码，避免由插补直接改变重复性评价。
- `filtered` 对应 `data/protein.csv`。各算法的标准矩阵是**进样 × 蛋白、log2 尺度**。R 只校正设计满秩且有效进样数至少为设计列数加 3 的蛋白；未支持的蛋白保留输入（详见 `support.csv`）。最终只填研究样本，QC 缺失不填。
- PCA 先逐蛋白中心化，缺失仅在计算 PCA 时用该蛋白均值代入。差异分析排除 QC，先按材料合并 log2 技术重复，每组至少两个独立材料，组间逐对 Welch 检验，在每个对比内做 BH 校正；log2FC 为 comparison 减 reference。该分析未单独建模板效应或插补不确定性，适用于探索。


## 开发与验证

运行 `python -m pytest -q -p no:cacheprovider`。参见[目录与模块职责](ARCHITECTURE.md)、[插补与评价](docs/imputation.md)。`docs/notes/` 保存项目历史说明，旧命令仅供追溯。
