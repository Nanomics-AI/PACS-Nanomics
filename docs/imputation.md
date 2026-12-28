# 插补模拟与评价

## 模块职责

- `simulation/sim_imputation.py` 调用同目录的 R 脚本生成掩码，读取掩码时核对样本与蛋白顺序。
- `simulation/imputation_benchmark.py` 按掩码运行算法，记录每轮输出和误差。显式启动新模拟可用 `python main.py --mode experiment --imputation --masks-only` 仅生成掩码，移除最后一个参数会执行拟合。
- `simulation/factorial.py` 研究 HELPs 特征与 QC 权重的独立影响，并可在相同掩码上保存验证预测。已有 PACS3 预测位于模拟运行中的 `factorial/<case>/PACS3.npz`。仅运行常规模拟不会自动生成这种归档。
- `data/simulation.py` 与 `data/predictions.py` 只读验证快照。论文分析由 `metrics/run_metrics.py` 调用 `metrics/imputation.py` 计算共同位置的 MAE、RMSE、Pearson r，散点只抽样展示。绘图由 `visualization/run_figures.py` 完成。
- `verification/imputation.py` 可通过 `python main.py --verify <模拟目录>` 复核。原始模拟的汇总文件与论文分析产生的 `imputation.csv` 分别保存。

## 缺失机制

当前验证设计的随机种子为 20261229，目标缺失率 0.10，MNAR 参数依次为 0、0.25、0.5、0.75、1，每档重复 10 次。既有实验使用各自的 simulation.json 和 masks/design.csv。

- 模拟对象为筛选后研究进样的已观测 log2 丰度。自然缺失和 QC 保持原样。两种算法共用同一掩码，先遮蔽再训练。
- MNAR 使用观测均值和标准差对应的正态分位数，加入标准差 0.01 的随机扰动，在低于阈值的位置按 MNAR 参数抽取。
- 原 R 脚本名为 MAR 的部分在剩余位置按常数概率 mistot × (1 − mnar) 抽取。结果标为 MCAR，仅指该随机分量。混合机制下会优先抽取低丰度位置，整体缺失并非完全随机。
- mistot 和 mnar 是生成参数，实际缺失率和占比以 masks/design.csv 为准。掩码按研究进样 × 蛋白的行优先顺序存成 gzip 压缩字节，0 保留、1 MCAR、2 MNAR。samples.csv 和 proteins.csv 保存轴顺序。

## 指标

- errors.csv 按轮次、方法和 ALL / MCAR / MNAR 输出。coverage 为有限预测数除以人工遮蔽数，范围 0 到 1。没有遮蔽时为空，有遮蔽但没有预测时为 0。mae 是有效预测的平均绝对误差，在模型输出上加回同一次拟合扣除的技术偏移，再与原始 log2 真值比较。mae_common 只用两种模型都预测成功的位置，配合 common_n 和 coverage 判断，不能只比较各自覆盖集合上的 mae。
- asw.csv 每轮每算法一行。参考论文 Figures/ASW_Supplementary_Figure.Rmd 的二维欧氏距离平均轮廓宽度。为统一两种模型的表示，取两边插补后所有研究样本均完整的共同蛋白，各自对校正后矩阵中心化并取前两个主成分。没有直接使用论文的 GMF 潜变量。asw 使用真实生物组，has_biogrp 为 false 时留空。plate_asw 以板号为标签，是独立的技术结构诊断。两者均不使用 QC。ASW 评价整张矩阵，不将同一轮的 MCAR 和 MNAR 分量重复计作两次聚类。
- errors_summary.csv、asw_summary.csv 提供各参数下的平均值、样本标准差和有效轮数。图表使用共同位置 MAE 和覆盖率。快速验证只检查计算链路，不用于模型排名。自然缺失的填补率和模拟 coverage 分母不同。
