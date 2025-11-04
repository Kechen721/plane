import csv
import pandas as pd
import datetime
from typing import List, Dict


def detect_delimiter(file_path: str) -> str:
    """自动检测CSV文件的分隔符"""
    with open(file_path, 'r', encoding='utf-8') as f:
        sample = f.read(1024 * 10)  # 读取前10KB内容用于检测
    sniffer = csv.Sniffer()
    try:
        dialect = sniffer.sniff(sample)
        return dialect.delimiter
    except csv.Error:
        # 检测失败时默认返回逗号
        return ','


def is_boolean(value) -> bool:
    """判断值是否为布尔类型（支持True/False、0/1、Yes/No等）"""
    if pd.isna(value):
        return False
    lower_val = str(value).strip().lower()
    return lower_val in ['true', 'false', '0', '1', 'yes', 'no']


def is_integer(value) -> bool:
    """判断值是否为整数（排除浮点数）"""
    if pd.isna(value):
        return False
    try:
        # 尝试转换为整数，且转换后与原始值字符串一致（避免"1.0"被误判为整数）
        int_val = int(float(str(value).strip()))
        return str(int_val) == str(value).strip()
    except (ValueError, TypeError):
        return False


def is_float(value) -> bool:
    """判断值是否为浮点数（不包含整数）"""
    if pd.isna(value) or is_integer(value):
        return False
    try:
        float(str(value).strip())
        return True
    except (ValueError, TypeError):
        return False


def is_date(value) -> bool:
    """判断值是否为日期（尝试多种常见格式）"""
    if pd.isna(value):
        return False
    date_str = str(value).strip()
    # 常见日期格式列表（可根据需求扩展）
    date_formats = [
        '%Y-%m-%d', '%Y/%m/%d', '%d-%m-%Y', '%d/%m/%Y',
        '%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S',
        '%m-%d-%Y', '%m/%d/%Y'
    ]
    for fmt in date_formats:
        try:
            datetime.datetime.strptime(date_str, fmt)
            return True
        except ValueError:
            continue
    return False


def detect_column_types(file_path: str, sample_size: int = 100) -> Dict[str, str]:
    """检测CSV每列的数据类型"""
    # 1. 检测分隔符
    delimiter = detect_delimiter(file_path)

    # 2. 读取数据（抽样，避免大文件处理过慢）
    df = pd.read_csv(
        file_path,
        delimiter=delimiter,
        nrows=sample_size,  # 只读取前sample_size行
        low_memory=False  # 关闭低内存模式，避免类型推断错误
    )

    # 3. 逐列判断类型
    column_types = {}
    for col in df.columns:
        # 提取非空值用于判断
        non_null_values = df[col].dropna().tolist()
        if not non_null_values:  # 全为空值
            column_types[col] = "empty"
            continue

        # 按优先级判断类型（布尔 > 整数 > 浮点数 > 日期 > 字符串）
        if all(is_boolean(v) for v in non_null_values):
            column_types[col] = "boolean"
        elif all(is_integer(v) for v in non_null_values):
            column_types[col] = "integer"
        elif all(is_float(v) for v in non_null_values):
            column_types[col] = "float"
        elif all(is_date(v) for v in non_null_values):
            column_types[col] = "date"
        else:
            column_types[col] = "string"

    return column_types


# 示例用法
if __name__ == "__main__":
    csv_file = "D:\Projects\plane\data\preprocessed\igcan_groups.csv"  # 替换为你的CSV文件路径
    types = detect_column_types(csv_file, sample_size=200)  # 可调整抽样行数

    print("CSV列类型检测结果：")
    for col, typ in types.items():
        print(f"列名: {col} → 类型: {typ}")