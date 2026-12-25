# 插补模拟与评价

主流程的自然缺失统计保留在 coverage.py。独立模拟使用 simulation.py、simulate.R、scoring.py，调用两个原生模型的工作由项目根目录 imputation_benchmark.py 完成。原始论文脚本 Impute_MAR_MNAR.R 和 NAguideR_functions.R 保留原样。前者直接参与模拟，后者提供其他插补方法，本次不把它们混入 PACS 和 omicsGMF 两条流程。

## 运行

在项目根目录运行 python main.py。模拟命令独立写入 output/数据集/imputation/时间戳，不更新常规分析的 results.json。没有 --imputation 时不会运行模拟。

```bash
# 三类机制各一次，前 100 个蛋白，仅检查流程
python main.py --config config/compare.yaml --imputation config/imputation/quick.yaml

# 完整蛋白集合，只检查抽样和掩码
python main.py --config config/compare.yaml --imputation config/imputation/paper.yaml --masks-only

# 仅拟合指定轮次，按相同配置重新生成所有掩码
python main.py --config config/compare.yaml --dataset dyf --imputation config/imputation/paper.yaml --cases mask_02_001

# 正式运行全部场景，每个数据集拟合两种方法各 50 次
python main.py --config config/compare.yaml --imputation config/imputation/paper.yaml

# 独立复核及生成图表，以下为已有快速验证结果
python main.py --verify output/dyf/imputation/20261224_181704_305165 output/sc/imputation/20261224_181704_305165
python main.py --report output/dyf/imputation/20261224_181704_305165
python main.py --report output/sc/imputation/20261224_181704_305165
```

默认使用系统 Rscript。可用 --rscript 指定 R，--mask-rscript 单独指定遮蔽用的 R，--pacs-python 指定 PACS 解释器，--gmf-library 指定 R 库目录。重复间均重新拟合。全量验证较慢，建议按 --cases 分批运行，每次使用独立目录。

## 缺失机制

依据 GMFProteomicsPaper 的 R-functions/Impute_MAR_MNAR.R 和 Data/CPTAC_data/CPTAC_data_preparation.Rmd。固定种子 100，目标缺失率 0.10，按原顺序对 MNAR 参数 0.25、0.50、0.75 重复 10 次。额外的 0 和 1 放在上述抽样之后，保留论文三档的随机数顺序。mask_02_001 表示 YAML 中第 2 个参数、第 1 次重复。

- 模拟对象为筛选后研究进样的已观测 log2 丰度。自然缺失和 QC 保持原样。两种算法共用同一掩码，先遮蔽再训练。
- MNAR 使用观测均值和标准差对应的正态分位数，加入标准差 0.01 的随机扰动，在低于阈值的位置按 MNAR 参数抽取。
- 原 R 脚本名为 MAR 的部分在剩余位置按常数概率 mistot × (1 − mnar) 抽取。结果标为 MCAR，仅指该随机分量。混合机制下会优先抽取低丰度位置，整体缺失并非完全随机。
- mistot 和 mnar 是生成参数，实际缺失率和占比以 masks/design.csv 为准。掩码按研究进样 × 蛋白的行优先顺序存成 gzip 压缩字节，0 保留、1 MCAR、2 MNAR。samples.csv 和 proteins.csv 保存轴顺序。quick 只取预处理矩阵前 100 列。

## 指标

- errors.csv 按轮次、方法和 ALL / MCAR / MNAR 输出。coverage 为有限预测数除以人工遮蔽数，范围 0 到 1。没有遮蔽时为空，有遮蔽但没有预测时为 0。mae 是有效预测的平均绝对误差，在模型输出上加回同一次拟合扣除的技术偏移，再与原始 log2 真值比较。mae_common 只用两种模型都预测成功的位置，配合 common_n 和 coverage 判断，不能只比较各自覆盖集合上的 mae。
- asw.csv 每轮每算法一行。参考论文 Figures/ASW_Supplementary_Figure.Rmd 的二维欧氏距离平均轮廓宽度。为统一两种模型的表示，取两边插补后所有研究样本均完整的共同蛋白，各自对校正后矩阵中心化并取前两个主成分。没有直接使用论文的 GMF 潜变量。asw 使用真实生物组，has_biogrp 为 false 时留空。plate_asw 以板号为标签，是独立的技术结构诊断。两者均不使用 QC。ASW 评价整张矩阵，不将同一轮的 MCAR 和 MNAR 分量重复计作两次聚类。
- errors_summary.csv、asw_summary.csv 提供各参数下的平均值、样本标准差和有效轮数。图表使用共同位置 MAE 和覆盖率。快速验证只检查计算链路，不用于模型排名。自然缺失的填补率和模拟 coverage 分母不同。

