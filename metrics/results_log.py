"""
把输出结果的内容描述写到Figure_log.txt和Table_log.txt中，方便后续生成报告。
"""

import os
import pandas as pd


def _append_log(log_path, tag, item_path, caption, extra_lines=None):
    """
    通用日志追加：写 tag、路径、caption 和可选附加行。

    Args:
        log_path: 日志路径
        tag: Figure或者Table
        item_path: 追加Figure或者Table的路径位置
        caption: 描述内容
        extra_lines: 额外的内容
    """
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"###{tag}###: {item_path}\n")
        log.write(f"###CAPTION###: {caption}\n")
        if extra_lines:
            for line in extra_lines:
                log.write(line + "\n")
        log.write("\n")


def log_figure(captions, key_figure, figure_path, addition=""):
    """
    把每张图的图注自动写入 Figure_log.txt。

    Args:
        captions: 以 key_figure 为索引的图注表，至少包含 "Description" 列。
        key_figure: 图标识符。
        figure_path: 图保存路径，日志写到其所在目录。
        addition: 额外描述。
    """
    log_path = os.path.join(os.path.dirname(figure_path) or ".", "Figure_log.txt")
    caption = str(captions.loc[key_figure]["Description"]) + addition
    _append_log(log_path, "FIGURE", figure_path, caption)


def log_table(descriptions, key_table, table_path, addition="", columns=None):
    """把每张表的说明自动写入 Table_log.txt。

    Args:
        descriptions: 以 key_table 为索引的表说明表，至少包含 "Description" 列。
        key_table: 表标识符。
        table_path: 表保存路径，日志写到其所在目录。
        addition: 额外描述。
        columns: 可选列名列表；未传时尝试从 descriptions.loc[key_table]["Columns"] 读取。
    """
    log_path = os.path.join(os.path.dirname(table_path) or ".", "Table_log.txt")
    caption = str(descriptions.loc[key_table]["Description"]) + addition

    if columns is None and "Columns" in descriptions.columns:
        columns = descriptions.loc[key_table]["Columns"]

    extra = []
    if columns is not None:
        if isinstance(columns, (list, tuple)):
            columns = ", ".join(map(str, columns))
        extra.append(f"###COLUMNS###: {columns}")

    _append_log(log_path, "TABLE", table_path, caption, extra)


def load_descriptions(filename):
    """读取模块自带的图表说明，以首列作为标识符。

    Args:
        filename: 图注或表说明文件名。
    """
    return pd.read_csv(os.path.join(os.path.dirname(__file__), filename), sep="\t", index_col=0)


def save_table(table, path, *, index=False):
    """写入表格并登记实际列名。

    Args:
        table: 结果数据框。
        path: 文件名主干与表说明标识符相同的 CSV 路径。
        index: 是否同时保存行索引。
    """
    columns = list(table.columns)
    if index:
        columns.insert(0, table.index.name or "sample_id")
    table.to_csv(path, index=index)
    log_table(load_descriptions("Tables_Description.tsv"), path.stem, path, columns=columns)
