# SC   /   Imputation   /   Pilot, first 100 proteins



![插补对比](figures/comparison.png)



[总体指标](tables/comparison.csv) · [分机制误差和覆盖率](tables/mechanisms.csv)



横轴为模拟参数，0 对应纯 MCAR，1 对应纯 MNAR。实际比例见本轮 masks/design.csv。

图中 MAE 仅比较两种方法都能预测的真值位置。覆盖率分母是全部人工遮蔽位置。

各点为已完成重复的均值，至少两次有效重复才显示标准差。ASW 按共同完整蛋白计算。

本次仅用于检查流程，不能据此判定模型优劣。

生物分组未知或不满足 ASW 条件，未展示生物 ASW。