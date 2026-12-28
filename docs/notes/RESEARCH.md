# PACS 研究流程与复现

默认配置和 `fit_sam` 保留。研究版由 `config/research.yaml` 显式启用。旧版 PACS 是此前的联合研究模型，另有 `fit_sam` 用于参考版本回归。研究流程的 GMF 使用 Python 联合目标，omicsGMF 使用 R 的 SGD，二者共享输入与秩，求解器和惩罚不同。

## 入口

```powershell
python main.py --workflow ablation --output-dir output/pacs_v2_norm --report-dir report/pacs_v2_norm --no-plot
python main.py --workflow full --config config/research.yaml --output-dir output/pacs_v2 --report-dir report/pacs_v2 --no-plot
python main.py --imputation config/imputation/pilot.yaml --config config/research.yaml --workers 5 --output-dir output/pacs_v2 --report-dir report/pacs_v2 --no-plot
```

在本机需要 WSL 的 R 库时，先运行以下命令，将末行参数用于上面的 full 和模拟命令。只运行一个数据集时可加 `--dataset wj`。默认读取 `input/data_info.json` 全部有效条目。计算线程数通过本次进程的环境变量控制。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$library = wsl.exe --exec wslpath -a -u (Resolve-Path '../../97 HELP git/PACS-97-HELPs-main/omicsGMF/R_library').Path
# 追加参数 --gmf-wsl --gmf-library "$library" --mask-rscript Rscript
```

每组数据使用 `python main.py --research-report 消融目录 常规目录 模拟目录 --dest 报告目录` 汇总，可以重复指定三元组。请指向含时间戳的独立目录。生成时会核对原始蛋白、元数据、协变量、重标肽、阶段约束、模拟掩码、模型输入、共同预测误差和 ASW。旧版双模型报告仍使用 `--comparison`。

## 模块与参数

- `models/stages.py` 解析 normalize、correct、impute 三项。每条流程从原始矩阵独立开始。模型入口为 `models/pacs/adapter.py` 的 run，沿用旧参数并接受可选 variant 和 conditional。算法内不绘图。
- `models/pacs/adaptive.py` 接受已对齐的 log₂ 矩阵。输入文件为重标肽 × samples。训练折按肽减去 QC 中位数。Soft 将特征截到 QC 各维极值，低于 80% 肽覆盖仍禁用。Weighted 按去公共漂移后残差 MAD 的倒数归一化，权重限制在 0.25 至 4，使用加权中位数和两个形状方向。Adaptive 可选整体漂移、普通或加权响应、丰度低高三分组之差以及一到两个形状方向。三折评估需要平均相对 RMSE 低于 0.98，任一材料不高于 1.05。没有方案通过时初始 β 为零，联合阶段仍可学习中位数响应。
- `metrics/plate_validation.py` 按板将 QC 标为留出，训练只读其他板 QC。全样本完整性和扫描点阈值沿用共同预处理，故属于固定肽段集下的验证。传统方法不训练 QC 响应。单次测量不计算 Study 重复 CV。
- `models/pacs/joint_design.py` 在研究版复用初始 HELPS 设计，按蛋白设置 QC 权重 min(16, 0.5 × Study 有效观测数 / max(QC 组内自由度, 1))。Δβ 岭惩罚为 32 × sqrt(QC 数 / max(QC 组内自由度, 1))。同材料 Study 重复对比保持权重 1。单次测量通过组别、截距和潜在结构建模，不对自己差分。仅扣 HELPS 与中心化板偏移。
- `models/pacs/detection.py` 在原始仪器尺度对联合预测分箱，从可见 Study 估计带随机漏检的正态检出曲线，按残差方差近似条件均值。只调整可预测的 Study 缺失位置，不读取掩码机制或真值。天然缺失与人工缺失混合，所属机制不可直接识别。斜率非正或没有可估计的曲线时沿用联合预测。
- 研究版在 `pacs/fit/primary` 保存 help_scores、help_design、help_weights、help_support、beta0、delta_beta、penalties 和技术偏移。Conditional 成功估计检出曲线时另存 detection 与 joint_prediction。外层留板的选择、预测和汇总在 `plate_validation`。新增特征候选在 adaptive 的 CANDIDATES 和 design 中登记，新增比较流程追加 YAML，模型名需唯一。
- pilot 使用新种子 20261227，全蛋白，每档一次。可用 `--repeats 10 --simulation-seed 20261228` 扩展。更换种子无法消除低丰度遮蔽的高度重合。报告采用共同预测位置的原始 log₂ MAE，按参数分别比较。单轮结果用于探索，不能替代外部验证。
