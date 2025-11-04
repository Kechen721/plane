import pandas as pd
import os
from src.train_val.config import igcan_config


def generate_anomaly_labels(raw_data_path: str):
    """
    从原始数据生成异常标签文件（适配你的数据集：列名=labels，值=0/1）
    参数：raw_data_path - 包含"航班号"和"labels"列的原始数据路径
    """
    # 读取原始数据，指定列类型避免混合类型警告
    raw_df = pd.read_csv(
        raw_data_path,
        low_memory=False,  # 关闭低内存检查，解决DtypeWarning
        dtype={
            "icao号": str,  # 确保航班号为字符串（对应icao号）
            "labels": int  # 确保异常标记为整数（0/1）
        }
    )

    # 关键修改：直接提取"航班号"和"labels"列，无需额外映射（因labels已为0/1）
    label_df = pd.DataFrame({
        "icao号": raw_df["icao号"].astype(str),  # 映射为模型所需的"icao号"列
        "anomaly_label": raw_df["labels"]  # 直接使用"labels"列的值（0=正常，1=异常）
    })

    # 去重：每个航班只保留一条标签记录（若原始数据有重复航班号）
    label_df = label_df.drop_duplicates(subset=["icao号"], keep="first")

    # 保存标签文件
    save_path = igcan_config.data["label_path"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    label_df.to_csv(save_path, index=False, encoding="utf-8")

    # 输出统计结果（验证异常标签是否正确提取）
    total = len(label_df)
    abnormal = label_df["anomaly_label"].sum()
    print(f"异常标签文件生成成功：{save_path}")
    print(f"统计：总航班数={total}，异常航班数={abnormal}（占比={abnormal / total:.2%}）")


if __name__ == "__main__":
    # 替换为你的原始数据集路径（确保该文件包含"航班号"和"labels"列）
    generate_anomaly_labels(raw_data_path="data/raw/raw_adsb_data.csv")