# PACS3 如何运行

入口是项目根目录的 `main.py`。以下命令都在项目根目录的 PowerShell 中执行。

- **首次运行**建议用 `experiment+analysis`，一次完成模型拟合、指标计算、绘图和报告生成。
- **已有结果**可直接用 `analysis`。不带参数的 `python main.py` 默认读取 [config/analysis.yaml](config/analysis.yaml) 中指定的运行编号，不会自动选择最新结果。

## 1. 了解目录结构

```text
项目根目录/
├── main.py                         # 运行入口
├── requirements.txt                # Python 依赖
├── config/
│   ├── experiment.yaml             # 只运行算法
│   ├── analysis.yaml               # 只分析已有结果
│   └── experiment+analysis.yaml    # 运行算法并分析本次结果
├── input/                          # 默认输入根目录
│   ├── data_info.json              # 数据集清单，文件名固定
│   ├── dyf/                        # 目录名与清单中的数据集名一致
│   │   ├── metadata.xlsx
│   │   ├── pg_matrix.tsv
│   │   ├── pr_matrix.tsv
│   │   └── Accurate_Quantification_Report_v4_HELPsTest_filtered.xlsx
│   ├── sc/
│   └── wj/
├── input_demo/                     # 可选的示例输入根目录
│   ├── data_info.json
│   └── dyf_demo/
├── models/                         # 算法实现和预设
├── pipeline/                       # 命令行参数和工作流
├── output/                         # 矩阵、模型快照和模拟预测
└── report/                         # 分析表、统计检验、图件和报告
```

## 2. 准备运行环境

1. **Python 环境**：请使用 Python 3.10+ 虚拟环境，并执行 `python -m pip install -r requirements.txt` 安装所需依赖。
2. **R 环境（可选）**：如需运行 `omicsGMF` 模块，请额外安装 R 包 `omicsGMF`。

## 3. 选择输入目录、算法配置和数据集

输入根目录 `input_dir` 默认为 `input/`。**清单必须命名为 `data_info.json`，并放在输入根目录下。** 清单中的每个顶层键对应一个同名子目录，子目录中的文件名按清单填写。可参考 [默认清单](input/data_info.json) 和 [示例清单](input_demo/data_info.json)。

首次试跑可使用示例数据并生成报告。将 `--input-dir` 指向包含清单的目录，用 `--dataset` 选择清单中的数据集。

```powershell
python main.py --config config/experiment+analysis_demo.yaml --mode experiment+analysis --input-dir ./input_demo --dataset dyf_demo
```

使用默认输入目录时可省略 `--input-dir`。例如，只运行 `input/dyf/` 并生成报告。

```powershell
python main.py --mode experiment+analysis --dataset dyf
```

实验时省略 `--dataset` 会运行清单中的全部数据集。可用 `--dataset dyf sc` 一次选择多个数据集。

若同时运行PACS3和omicsGMF，需要指定omicsGMF包所在位置，例如，使用 [默认清单](input/data_info.json) 进行参考：

````
$library = "/mnt/c/Work/SH/PACS/97 HELP git/PACS-97-HELPs-main/omicsGMF/R_library"

python main.py --config config/experiment.yaml --gmf-wsl --gmf-library "$library"
````

### 目录选择

目录通过命令行或环境变量设置，工作流 YAML 不接受 `input_dir` 等目录字段。命令行参数优先于环境变量，环境变量未设置或为空时使用项目根目录下的默认目录。

| 命令行参数 | 环境变量 | 默认目录 | 用途 |
|---|---|---|---|
| `--input-dir` | `PACS_INPUT` | `input/` | 实验读取 `data_info.json` 和原始数据 |
| `--output-dir` | `PACS_OUTPUT` | `output/` | 实验写入结果，分析读取已有结果 |
| `--report-dir` | `PACS_REPORT` | `report/` | 保存分析表、检验结果、图件和报告 |

###算法配置选择

| 命令 | 功能 |
|---|---|
| `python main.py --config config/experiment.yaml` | 只运行算法，用新编号保存矩阵和模型结果 |
| `python main.py --config config/analysis.yaml` | 读取指定编号的常规结果，计算指标、统计检验、绘图并生成报告。可选用匹配的模拟结果做插补评价 |
| `python main.py --config config/experiment+analysis.yaml` | 运行算法并分析本次新结果。默认不生成模拟掩码，也不读取历史模拟预测 |

也可直接使用 `--mode experiment`、`--mode analysis` 或 `--mode experiment+analysis` 选择对应配置。显式命令行参数覆盖 YAML 中的对应设置。运行 `python main.py --help` 查看全部参数。

## 4. 查找结果和报告

默认的 `source` 是 `validation`。每次常规实验生成一个新的 `run_id`，同一次运行的多个数据集共用该编号。

- **实验结果**保存在 `output/<source>/<数据集>/<run_id>/`。查看 `config.json` 确认本次配置，查看 `results.json` 确认结果清单。自动选秩记录见各方法的 `rank_selection.csv`。
- **分析报告**保存在 `report/paper/<source>/<run_id>/<数据集>/<方法组合>/<模拟编号或 observed>/`。未开启模拟评价时使用 `observed`。打开 `index.html` 查看报告，离线分享时复制整个目录。启用 PDF 后也可单独分发 `PACS_Analysis_Report.pdf`。

分开运行实验和分析时，先在 `output/validation/dyf/` 下确认运行编号，再更新 `config/analysis.yaml` 的 `run_id` 或通过 `--run-id` 指定。若实验自定义了 `--output-dir`，分析时也要指向同一目录。分析模式通过 `results.json` 查找该编号下的所有数据集，可用 `--dataset` 限定范围，无需原始输入。

## 常用操作

以下命令彼此独立。示例中的编号可替换为本机已有的运行编号。

```powershell
# 分析指定的常规结果，跳过配对插补评价
python main.py --source validation --no-imputation-benchmark --run-id 20261226_143920_213338

# 使用分析配置中的运行编号，只重绘 dyf 的图件
python main.py --dataset dyf --only figures

# 使用已有表格和图件重新生成报告
python main.py --only report

# 复核指定运行目录
python main.py --verify output/validation/dyf/20261226_143920_213338
```

`--only` 仅用于分析模式，可选 `metrics`、`statistics`、`figures` 或 `report`。单独运行某一步不会补跑上游步骤。缺少表格或图件时，先运行完整分析。单独重绘不会调用模型。可用 `--no-figures`、`--enable-figures` 等开关控制阶段。

当前分析配置默认关闭配对插补评价。需要评价时，同时传入 `--imputation-benchmark` 和 `--simulation-id <模拟编号>`。切换常规运行后应重新确认模拟结果与本次输入和参数匹配，或用 `--no-imputation-benchmark` 跳过评价。