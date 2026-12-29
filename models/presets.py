"""固定 PACS3 与 omicsGMF 预设，按次创建，防止 CLI 覆盖污染后续运行。"""


def experiment_options():
    """复用已验收的归一化、校正、插补组合和数值参数。"""
    return {
        "precursors": True,
        "filter": False,
        "min_study": 3,
        "feature_covariates": {"PACS3": True, "omicsGMF": True},
        "helps": "p8_7_complete_all",
        "seed": 12007,
        "rank": "auto",
        "compare_distributions": True,
        "plot": False,
        "pipelines": {
            "PACS3": {
                "normalize": "helps-adaptive",
                "correct": "joint-normalization",
                "qc_policy": "pooled",
                "research": True,
                "impute": "conditional",
            },
            "omicsGMF": {
                "normalize": "center-median",
                "correct": "omicsGMF",
                "impute": "omicsGMF",
            },
        },
    }
