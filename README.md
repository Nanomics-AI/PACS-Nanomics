# PACS 架构

````
.
├── main.py                 # 统一入口
├── input/                  # 原始数据 + data_info.json（唯一数据来源声明）
├── config/                 # 算法配置文件 YAML
├── data/                   # 数据加载、预处理、HELP 筛选
├── models/                 # 算法adapter（后期更新pacs算法，在这里替换）
├── metrics/                # 质量指标、PCA、差异分析、缺失机制分类评估等，以及绘图
├── report/                 # 比较汇总
└── simulation/             # 模拟实验
````

更新中，未完成