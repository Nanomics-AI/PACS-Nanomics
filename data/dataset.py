"""
数据集的统一加载与校验。

data_info.json 是每个数据集的唯一输入来源，本模块负责读取、校验
并解析其中记录的文件名，避免数据集信息散落在多个配置文件中。
"""

import json
from pathlib import Path

from .files import require

# 每个数据集条目必须包含的基础输入文件，值为对应的配置键。
REQUIRED_FILES = ("metadata", "protein")

# 可选文件，是否真正需要由运行选项（precursors / helps）决定。
OPTIONAL_FILES = ("peptide", "helps")


def load_info(info_file, inputs_dir):
    """读取并校验 data_info.json，返回按数据集名索引的配置字典。

    Args:
        info_file: data_info.json 的路径。
        inputs_dir: 各数据集目录所在的父目录（input 目录）。

    Returns:
        数据集名到配置字典的映射，值为 None 的数据集（尚未准备数据）会被剔除。

    Raises:
        ValueError: 配置结构不完整、文件名无法唯一定位或材料列缺失时抛出。
    """
    raw = json.loads(Path(info_file).read_text(encoding="utf-8-sig"))
    require(isinstance(raw, dict), "data_info.json 顶层必须是对象")

    info = {}
    for name, cfg in raw.items():
        require(name.isidentifier(), f"数据集名不是合法标识符：{name}")
        if cfg is None:
            # 尚未准备数据的数据集直接跳过，不参与运行。
            continue
        require(isinstance(cfg, dict), f"数据集 {name} 的配置必须是对象")
        checked = dict(cfg)
        for key in REQUIRED_FILES:
            require(
                key in checked and checked[key], f"数据集 {name} 缺少必需字段 {key}"
            )
        for key in REQUIRED_FILES + OPTIONAL_FILES:
            if checked.get(key):
                require(
                    isinstance(checked[key], str),
                    f"数据集 {name} 的 {key} 必须是文件名",
                )
        # 是否有真实生物分组，缺省为 True。
        checked["has_biogrp"] = bool(checked.get("has_biogrp", True))
        # 研究样本是否存在跨 plate 的重复测量，缺省为 True。
        checked["repeat"] = bool(checked.get("repeat", True))
        info[name] = checked

    validate_files(info, inputs_dir)
    return info


def validate_files(info, inputs_dir):
    """校验每个数据集声明的文件在对应目录下能唯一定位。

    data_info.json 中的文件名允许是「搜索软件加前缀」后的通配目标，
    这里用 resolve_file 的同一套规则做启动前的预检，提前暴露配置失真。
    """
    from .files import resolve_file

    for name, cfg in info.items():
        folder = Path(inputs_dir) / name
        require(folder.is_dir(), f"数据集目录不存在：{folder}")
        for key in REQUIRED_FILES:
            resolve_file(folder, cfg[key])


if __name__ == "__main__":
    # 测试一下
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--info",
        type=Path,
        default="input/data_info.json",
        help="data_info.json 的路径",
    )
    parser.add_argument(
        "--inputs", type=Path, default="input", help="各数据集目录所在的父目录"
    )
    args = parser.parse_args()
    print(load_info(args.info, args.inputs))
