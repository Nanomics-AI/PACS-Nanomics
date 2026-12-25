"""
通用功能函数
"""

import json
import pandas as pd
from pathlib import Path


def read_matrix(file, sheet_name=None):
    """
    支持 tsv、csv、xlsx、xls 格式的矩阵文件读取。

    Args:
        file: 文件路径。
        sheet_name: Excel 文件的表名或序号，默认 None（使用第一个工作表）。其他格式忽略。

    Returns:
        DataFrame
    """
    path = Path(file)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    elif suffix == ".tsv":
        return pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    elif suffix in [".xlsx", ".xls"]:
        # pandas 中 sheet_name=None 会读取所有 sheet 并返回 dict，
        # 这里默认取第一个 sheet (0)
        sheet = 0 if sheet_name is None else sheet_name
        return pd.read_excel(path, sheet_name=sheet)
    else:
        raise ValueError(f"不支持的矩阵文件格式：{path}")


def require(condition, message):
    """
    报错函数
    """
    if not condition:
        raise ValueError(message)


def write_csv(table, path):
    table.to_csv(path, encoding="utf-8")


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def resolve_file(folder, name):
    """在文件夹中定位指定名称的文件，允许使用通配符。

    Args:
        folder (Path): 文件夹路径。
        name (str): 文件名或通配符。

    Returns:
        Path: 找到的文件路径。
    """
    path = folder / name
    if path.is_file():
        return path
    # 允许搜库软件给矩阵加报告前缀，存在歧义时要求明确指定。
    matches = list(folder.glob("*." + name))
    if len(matches) != 1:
        raise FileNotFoundError(f"无法唯一定位 {path}，候选 {matches}")
    return matches[0]
