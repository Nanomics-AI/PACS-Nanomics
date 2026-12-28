# PACS 工作流架构

`main.py` 是用户启动算法的唯一入口。运行模式和目录设置见 [README](README.md)。用户只维护三份工作流 YAML，分析不读取当前算法预设，不访问原始输入。

## 代码边界

| 目录 | 职责 |
|---|---|
| config | experiment、analysis、experiment+analysis 三个运行方案 |
| pipeline | cli 解析命令，workflow 合并阶段开关、发现结果并调度，experiment 组织实验，runtime 隔离解释器参数，tasks 调度复核及专项任务 |
| data | 输入校验、预处理、快照与预测读取、遮蔽指纹核对 |
| models | 预设、合法组合检查、PACS 和 omicsGMF 的适配器与算法 |
| simulation | 掩码模拟、逐轮拟合与两因素消融 |
| metrics | 计算 PCA、CV、插补误差、配对检验等，不依赖绘图或 HTML |
| visualization | 所有 Matplotlib 图件，包括阶段质量图和论文图 |
| reporting | 组装报告、模板和下载链接 |
| verification | 从已保存的矩阵和掩码复核结果 |
| tests | 模块与工作流回归测试 |

## 论文分析的调用关系

`main.py` 启动工作流，`pipeline/workflow.py` 的 `analyze()` 根据配置依次调用下列函数。仅在启用相应步骤时导入其入口。三个 `run_*.py` 模块供工作流调用，命令行入口仍为 `main.py`。

| 开关 | 调用位置 | 职责 |
|---|---|---|
| metrics | `metrics/run_metrics.py` 的 `observed()` | 汇总实测矩阵的阶段指标、归一化比较和选秩记录 |
| metrics 且指定模拟运行 | `metrics/run_metrics.py` 的 `benchmark()` | 比较共同遮蔽位置的插补误差，生成散点图抽样表 |
| statistics | `metrics/run_metrics.py` 的 `statistics()` | 读取已生成的指标表，按板或掩码配对检验，写入 `tests.csv` |
| figures | `visualization/run_figures.py` 的 `render()` | 读取表格并绘图 |
| report | `reporting/run_report.py` 的 `generate()` | 组装 HTML 报告 |

实测数据比较、插补误差与选秩核对分别在 `metrics/observed.py`、`metrics/imputation.py` 和 `metrics/rank_selection.py`。绘图函数在 `visualization/comparison_plots.py` 和 `visualization/Distribution_plotting.py`。报告组件在 `reporting/components.py`，读取同目录的 `paper.css` 和 `paper.js`。各阶段通过已保存的表格和图件传递结果，复用计算或绘图函数时直接导入对应模块。

归一化 CV 和丰度密度由 `metrics/normalization.py` 计算。通用评分、PCA 和配对检验分别在 `metrics/scoring.py`、`metrics/pca.py` 和 `metrics/paired_significance.py`。常规阶段评价由 `pipeline/stage.py` 直接调用 `metrics/stage.py` 的 `evaluate()`。

## 数据流

- 实验从数据清单读取原始文件，质量筛选后将相同矩阵交给各算法。HELPs 只允许与 PACS 联合校正，单独归一化允许独立评价。PACS 通过一次联合拟合返回各阶段结果。
- 仅实验模式不执行论文分析。联合模式将当次返回的清单路径直接传给分析流程，不通过最近运行指针查找结果。
- 分析读取 `output` 的清单和快照，将表格写入 `report`。统计、绘图和 HTML 按顺序消费已保存的表格，关闭的模块不会被自动补跑。
- 模拟数据与常规数据的运行编号彼此独立。复核配对预测前检查数据声明、种子、选秩策略、源矩阵和掩码。自动模式允许各数据集、方法、外层掩码实际选出的秩不同。插补值恢复到原始 log2 尺度后才与真值比较。
- PACS3 的内部验证在 `models/pacs/rank_selection.py`，只复用 QC 学到的初始校准，遮蔽后重算支持集合与联合模型。omicsGMF 的 `models/omicsGMF/fit.R` 用原生交叉验证选秩。两条路径选择完毕后都按原种子完成正式拟合，统计和报告模块只读选秩记录。
- 既有常规清单可能列有以前生成的分析图表。独立复核以算法快照和矩阵为准；随运行显式登记的分析目录仍须完整。论文分析可从矩阵重新生成。

## 四、我（用户）反复强调、已经固化下来的铁律

这些是我在过去几轮里明确拍板定下的，**Codex 改代码时必须遵守，不要推翻**：

1. **算法必须模块化、固定入口**。`models/pacs/` 和 `models/omicsGMF/` 各自只暴露一个 `adapter.run(...)` 入口，主流程（`stages.py`）通过这个入口调用，不关心内部实现。后期换/升级 PACS 只改 `models/pacs/` 目录内部，入口签名不动。

2. **`read_matrix` 统一不设索引**（读原始表），由各读取函数自己 `set_index`。不要再改回 `index_col=0`。

3. **输入数据格式已严格统一**：
   - metadata 必要列：`sample_id`、`sample_name`、`group`、`plate`；材料列**固定为 `sample_name`**（不再用 `material` 字段）。
   - 蛋白/肽段矩阵的样本列名已经是**干净的 `sample_id`**（无路径、无 `.raw` 后缀），不需要"进样名匹配"逻辑。
   - `group == "QC"` 是校准样本，其余是研究样本。

4. **`data_info.json` 的字段**：`metadata`/`protein`（必需）、`peptide`/`helps`/`helps_sheet`（可选）、`has_biogrp`（是否有真实生物分组）、`repeat`（研究样本是否有跨 plate 重复测量）。`null` 的数据集自动跳过。

5. **阶段名与文件名是两回事**：
   - `filtered` 是**阶段名/指标名**（`LABELS["filtered"]`、`metrics["filtered"]`），保留不变。
   - 预处理产出的蛋白矩阵**文件名**叫 `protein.csv`（原来叫 filtered.csv，已改名）。

6. **HELP 分两层**：`processing_helps`（读文件）→ `filter_helps`（纯算法，接受 DataFrame）。测试直接调 `filter_helps`，不碰文件读取。

7. 模块自测归入 tests，用户统一通过 main.py 启动工作流。PACS 适配器保留独立解释器所需的内部子进程入口。

8. **中文注释**：代码注释和 docstring 必须用中文（标识符、API 名保持英文）。

---

## 五、两个算法 adapter 的接口契约（务必保持一致）

> **两者的本质关系**：PACS 基于 omicsGMF。归一化、校正、插补两个都有；PACS 额外在 QC 上拟合「HELP 差异 ↔ 蛋白差异」的关系并迁移到 study。对比时要保持两者的归一化/校正/插补环节尽量一致，重点衡量 PACS 多出的「QC→study 迁移」这一环。

### PACS —— `models/pacs/adapter.py`

```python
def run(y, meta, helps, features, out, seed, impute, *, basic=False):
    """由同一次拟合产生技术校正后的观测值和可选的研究样本预测。
    - y:        sample × protein 的 log2 丰度
    - meta:     sample_id 为索引的元数据（需 role/material_id/plate/biological_group）
    - helps:    HELP 矩阵（sample 为列）
    - features: 蛋白协变量（可为 None）
    - impute:   True 时同时返回研究样本插补预测
    - 返回:     (observed, prediction)，prediction 在 impute=False 时为 None
    """
```

实现方式：把矩阵写成 `protein.csv`/`help.csv`/`metadata.csv` 等输入文件，**子进程**调用 `models.pacs.adapter`，再读回 `normalized_observed.csv` / `study_imputed.csv`。

核心入口为 `models/pacs/algorithm.py` 的 `fit`。固定加标默认 `spike_log2=0`。同一材料的技术重复使用相同的 `material_id`，单次测量各用独立编号。QC 至少需要 5 次有效运行，每种 QC 材料至少 3 次。

在相同 QC 材料内，对每个蛋白的有效观测同时中心化丰度和 HELP 设计矩阵，以岭回归学习 β。Study 的设计矩阵沿用 QC 中心和尺度，固定校正为 `Y - Xβ`。单次测量无法独立识别自身基线，GMF 用蛋白均值、低秩项和可选蛋白协变量表示生物信号。联合拟合的技术增量受 QC 约束并按蛋白筛选，最终观测值只扣技术偏移。

默认初始归一化仅允许 HELPS 特征，传统方法在 `models/baseline_normalization`。第二阶段由 `joint_design.py` 把 HELPS、中心化板号及分组设计交给 GMF，QC 和同材料重复差分共同约束技术项。分组和低秩信号保留。旧版的重复材料迁移和潜在残差分支仅供 `fit_sam` 回归核对。

### omicsGMF —— `models/omicsGMF/adapter.py`

```python
def run(y, meta, out, seed, rank, impute, *, correct=True):
    """通过相对路径交换矩阵，兼容本机 R 和 Windows 下的 WSL。
    - 返回: (observed, prediction)
    """
```

实现方式：写 `matrix.csv`/`metadata.csv`，用 `Rscript fit.R` 调用，读回 `adjusted.csv` / `predicted.csv`。

---

## 六、我对 Codex 的明确要求（请直接转述）

1. 改代码前先读本文档和相关模块，理解现有架构，**不要推翻已固化的约定**。
2. 简单优于复杂，可读性优于技巧性，**不要过度设计、不要提前抽象**。
3. 不要为了未来可能的需求提前写接口或中间层。
4. 改函数签名时，**先 grep 所有调用点**，确保签名和调用一致（这是本项目反复出现的坑）。
5. 删除/重构/改 git 历史/改环境配置等破坏性操作，必须先跟我确认。
6. 保持中文注释，代码行为要能被注释和 docstring 准确说明。

## 新增算法和报告说明

- 在 `models/presets.py` 的 `experiment_options()["pipelines"]` 中配置方法名称及 `normalize`、`correct`、`impute` 标识。实际运行还需在 `models/stages.py` 接入对应实现，检查 `pipeline/cli.py` 允许的方法、工作流配置和相关图表、选秩、模拟配对逻辑。当前模拟比较固定为 PACS3 与 omicsGMF。
- 在 `reporting/algorithms.py` 的 `STEP_DESCRIPTIONS` 中按阶段和标识填写说明。同一方法可以在不同阶段使用不同文案。报告读取已保存的 `config.json`，只展示 `stages.csv` 中已执行的阶段。修改文案后可运行 `python main.py --only report`。
- 对有真实分组的实验，`metrics/difference_analysis.py` 用 Filter 与各方法插补前的末次观测矩阵生成 `differential.csv` 和 `volcano_summary.csv`。每个组对输出一张包含各方法的火山图。没有有效组对时省略整节。
- `imputation.csv` 中每轮每种机制的 `predicted / masked` 为方法自身的 `coverage`，`common_n / masked` 为 `common_coverage`。两者为 0 至 1 的比例。MAE、RMSE、Pearson r 仅在所有方法都能预测的位置上计算。旧版结果首次升级需运行 `python main.py` 重建指标、图表与报告。
