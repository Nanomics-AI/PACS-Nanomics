"""读取运行清单和阶段报告位置。"""
import json
from pathlib import Path


def analysis_root(run):
    """读取保存的分析目录，兼容自带分析表的历史快照。"""
    run = Path(run)
    manifest = run / "results.json"
    if manifest.exists():
        target = json.loads(manifest.read_text(encoding="utf8")).get("analysis_dir")
        if target:
            return Path(target)
    return run


def load(source):
    """读取运行目录、运行清单或带 base 的数据集清单。

    Args:
        source: 目录或 results.json 文件路径。
    """
    source = Path(source)
    if source.is_dir():
        source = source / "results.json"
    result = json.loads(source.read_text(encoding="utf8"))
    return result, source.parent / result.get("base", "")
