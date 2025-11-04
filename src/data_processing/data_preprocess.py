import pandas as pd
import numpy as np
import warnings
import os
from scipy.interpolate import interp1d

warnings.filterwarnings('ignore')


def preprocess_adsb_data(
        raw_csv_path: str,
        output_preprocessed_path: str = "../data/preprocessed/igcan_preprocessed_traj.csv",
        igcan_features: list = ["纬度", "经度", "气压高度", "速度", "航向"],
        target_time_steps: int = 1000  # 目标时间步数，可修改
) -> pd.DataFrame:
    """
    对原始ADS-B数据进行预处理，适配IGCAN模型输入要求
    核心依据：
    - paper-architecter.pdf 4.1：ADS-B数据需包含5维轨迹特征（纬度、经度、高度、速度、航向）
    - paper-architecter.pdf 3.4：需计算相对时间（用于位置编码PE）
    - presentation.pdf 插值逻辑：需避免时间重复（防止除零错误）
    - 新增：统一每个航班的时间步为target_time_steps，通过线性插值实现

    参数:
        raw_csv_path: 原始ADS-B数据文件路径（需包含"icao号"、"时间"及5维特征列）
        output_preprocessed_path: 预处理后数据保存路径
        igcan_features: IGCAN模型要求的5维轨迹特征列名（paper-architecter.pdf 4.1定义）
        target_time_steps: 目标时间步数，每个航班将被插值为该数量的时间步（默认1000）

    返回:
        preprocessed_df: 预处理后的DataFrame，含"icao号"、"绝对时间"、"相对时间"及5维特征
    """
    # --------------------------
    # 1. 读取原始数据，筛选IGCAN必需列
    # --------------------------
    required_cols = ["icao号", "时间"] + igcan_features
    try:
        raw_df = pd.read_csv(
            raw_csv_path,
            dtype={"icao号": str},
            usecols=required_cols,
            low_memory=False
        )
    except ValueError as e:
        raise ValueError(
            f"原始数据缺少IGCAN必需列（{required_cols}），错误信息：{e}\n"
            "请确保原始ADS-B数据包含'icao号'、'时间'及5维轨迹特征（纬度、经度、气压高度、速度、航向）"
        )

    # --------------------------
    # 2. 时间列处理：转换格式+计算相对时间
    # --------------------------
    raw_df["时间"] = pd.to_datetime(raw_df["时间"], errors="coerce")
    raw_df["相对时间"] = raw_df.groupby("icao号")["时间"].transform(
        lambda x: (x - x.min()).dt.total_seconds()
    )

    # --------------------------
    # 3. 数据清洗：移除空值+去重
    # --------------------------
    null_cols = ["icao号", "时间", "相对时间"] + igcan_features
    preprocessed_df = raw_df.dropna(subset=null_cols).reset_index(drop=True)
    preprocessed_df = preprocessed_df.drop_duplicates(
        subset=["icao号", "相对时间"],
        keep="first"
    )
    preprocessed_df = preprocessed_df.sort_values(
        by=["icao号", "相对时间"]
    ).reset_index(drop=True)

    # --------------------------
    # 新增：4. 统一时间步长（插值到目标时间步数）
    # 依据：模型输入需要固定长度的时序数据，便于批量训练
    # --------------------------
    # 按航班分组处理
    icao_groups = preprocessed_df.groupby("icao号")
    interpolated_dfs = []

    for icao, group in icao_groups:
        # 过滤时间步不足的航班（至少需要2个时间点才能插值）
        if len(group) < 2:
            warnings.warn(f"航班 {icao} 时间步不足（{len(group)}个），已跳过（需≥2个时间步用于插值）")
            continue

        # 提取原始数据
        original_rel_time = group["相对时间"].values
        original_features = group[igcan_features].values.T  # 形状：(5, T_original)

        # 生成目标时间点（均匀分布在原始时间范围内）
        target_rel_time = np.linspace(
            original_rel_time.min(),
            original_rel_time.max(),
            target_time_steps
        )

        # 对每个特征列进行线性插值
        interpolated_features = []
        for feat in original_features:
            interp_func = interp1d(original_rel_time, feat, kind="linear", assume_sorted=True)
            interpolated_feat = interp_func(target_rel_time)
            interpolated_features.append(interpolated_feat)

        # 重构插值后的DataFrame
        interpolated_group = pd.DataFrame({
            "icao号": icao,
            "相对时间": target_rel_time,
            # 绝对时间使用插值后的相对时间反推（保持与原始时间起点一致）
            "时间": group["时间"].min() + pd.to_timedelta(target_rel_time, unit="s")
        })

        # 添加插值后的特征列
        for i, feat_name in enumerate(igcan_features):
            interpolated_group[feat_name] = interpolated_features[i]

        interpolated_dfs.append(interpolated_group)

    # 合并所有插值后的航班数据
    if not interpolated_dfs:
        raise ValueError("所有航班均因时间步不足被过滤，请检查原始数据质量")
    preprocessed_df = pd.concat(interpolated_dfs, ignore_index=True)

    # --------------------------
    # 5. 保存预处理结果+输出统计信息
    # --------------------------
    preprocessed_df.to_csv(output_preprocessed_path, index=False, encoding="utf-8")

    total_flights = preprocessed_df["icao号"].nunique()
    total_records = len(preprocessed_df)
    print(f"ADS-B数据预处理完成！")
    print(f"--------------------------")
    print(f"原始数据路径：{raw_csv_path}")
    print(f"预处理后数据路径：{output_preprocessed_path}")
    print(f"--------------------------")
    print(f"关键统计信息：")
    print(f"- 总航班数：{total_flights} 个（已过滤时间步不足的航班）")
    print(f"- 总记录数：{total_records} 条（每个航班固定为 {target_time_steps} 个时间步）")
    print(f"- 模型输入特征：{igcan_features}（共{len(igcan_features)}维）")
    print(f"- 每条记录包含：icao号、绝对时间、相对时间、5维轨迹特征")
    print(f"--------------------------")

    return preprocessed_df


if __name__ == "__main__":
    RAW_ADSB_PATH = "data/raw/raw_adsb_data.csv"
    OUTPUT_PATH = "data/preprocessed/igcan_preprocessed_traj.csv"

    # 可在此处修改目标时间步数
    TARGET_TIME_STEPS = 10000  # 例如改为500或2000

    print("尝试读取的文件路径：", RAW_ADSB_PATH)
    print("文件是否存在：", os.path.exists(RAW_ADSB_PATH))
    print("是否为文件：", os.path.isfile(RAW_ADSB_PATH))

    preprocessed_data = preprocess_adsb_data(
        raw_csv_path=RAW_ADSB_PATH,
        output_preprocessed_path=OUTPUT_PATH,
        target_time_steps=TARGET_TIME_STEPS  # 传入目标时间步数
    )

    print("\n预处理数据示例（前5条）：")
    print(preprocessed_data[["icao号", "时间", "相对时间", "纬度", "经度", "气压高度", "速度", "航向"]].head())