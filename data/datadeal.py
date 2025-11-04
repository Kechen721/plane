import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import interp1d
from sklearn.metrics.pairwise import cosine_similarity
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# 1. 配置IGCAN模型关键参数（来自论文4.2）
# --------------------------
IGCAN_CONFIG = {
    "traj_features": ["纬度", "经度", "气压高度", "速度", "航向"],  # IGCAN要求的5维特征
    "transformer_layers": 6,  # Transformer编码器层数
    "transformer_heads": 8,  # 注意力头数
    "transformer_hidden_dim": 512,  # 隐藏层维度
    "similarity_thresh": 0.7,  # 群体分组相似度阈值θ
    "max_group_size": 10,  # 群体最大大小（Top10相似轨迹）
    "target_time_step": 1  # 统一点数的时间步间隔（秒/步）
}


# --------------------------
# 2. Transformer编码器（用于轨迹嵌入计算，论文3.3/3.4）
# --------------------------
class TrajTransformerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads):
        super(TrajTransformerEncoder, self).__init__()
        # 输入特征映射：5维→隐藏维度
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        # 位置编码（PE）：论文3.4，基于正弦余弦
        self.pos_encoder = nn.Embedding(10000, hidden_dim)  # 最大时间步10000（足够覆盖航班飞行时间）
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,  # 论文常用设置：4倍隐藏维度
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        """
        x: 单个轨迹的特征序列，shape=(T, input_dim)，T=时间步，input_dim=5
        返回：Transformer编码后的特征，shape=(T, hidden_dim)
        """
        T = x.shape[0]
        # 输入映射：(T,5)→(T, hidden_dim)
        x_proj = self.input_proj(x)  # (T, hidden_dim)
        # 位置编码：生成0~T-1的位置索引，shape=(T, hidden_dim)
        pos_idx = torch.arange(T, device=x_proj.device).unsqueeze(1)  # (T,1)
        pos_emb = self.pos_encoder(pos_idx)  # (T, hidden_dim)
        # 特征+PE：论文3.4的X_i+PE
        x_with_pe = x_proj + pos_emb  # (T, hidden_dim)
        # Transformer编码
        encoded = self.transformer_encoder(x_with_pe)  # (T, hidden_dim)
        return encoded


# --------------------------
# 3. 数据预处理（适配IGCAN 5维特征）
# --------------------------
def preprocess_raw_data(raw_csv_path):
    """
    读取原始ADS-B数据，筛选IGCAN所需5维特征，处理时间和空值
    raw_csv_path: 原始数据路径
    返回：预处理后的DataFrame
    """
    # 读取数据，仅保留IGCAN需要的列
    required_cols = ["icao号", "时间"] + IGCAN_CONFIG["traj_features"]
    df = pd.read_csv(
        raw_csv_path,
        dtype={"icao号": str},
        usecols=required_cols,
        low_memory=False
    )

    # 处理时间列：转为datetime，计算每个航班的相对时间（起飞后秒数，用于后续时序对齐）
    df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
    df = df.dropna(subset=["icao号", "时间"] + IGCAN_CONFIG["traj_features"])  # 删除关键列空值
    df = df.sort_values(["icao号", "时间"]).reset_index(drop=True)

    # 计算每个航班的相对时间（起飞时刻为0秒）
    df["相对时间"] = df.groupby("icao号")["时间"].transform(
        lambda x: (x - x.min()).dt.total_seconds()
    )

    # 去重：同一航班同一相对时间仅保留1条记录（避免时间重复导致插值除零）
    df = df.drop_duplicates(subset=["icao号", "相对时间"], keep="first")

    print(f"数据预处理完成：共{len(df)}条记录，{df['icao号'].nunique()}个航班，特征列={IGCAN_CONFIG['traj_features']}")
    return df


# --------------------------
# 4. 相似度分组（论文3.3：基于轨迹嵌入的余弦相似度）
# --------------------------
def compute_traj_embedding(traj_features, transformer_model, device):
    """
    计算单个轨迹的嵌入向量e_i（论文3.3公式1）
    traj_features: 单个航班的特征序列，shape=(T,5)
    transformer_model: TrajTransformerEncoder实例
    device: 计算设备（cpu/cuda）
    返回：轨迹嵌入e_i，shape=(hidden_dim,)
    """
    # 转为Tensor
    x = torch.tensor(traj_features.values, dtype=torch.float32).to(device)  # (T,5)
    # Transformer编码
    encoded = transformer_model(x)  # (T, hidden_dim)
    # 平均池化（AvgPool）：论文3.3公式1
    embedding = torch.mean(encoded, dim=0).detach().cpu().numpy()  # (hidden_dim,)
    return embedding


def similarity_based_grouping(preprocessed_df, transformer_model, device):
    """
    基于轨迹嵌入的余弦相似度分组（论文3.3）
    preprocessed_df: 预处理后的DataFrame
    transformer_model: TrajTransformerEncoder实例
    device: 计算设备
    返回：groups_dict（群体字典，key=群体ID，value=该群体的icao号列表）
          icao_embeddings（每个icao号的嵌入向量，key=icao，value=embedding）
    """
    # 步骤1：为每个航班计算轨迹嵌入
    icao_list = preprocessed_df["icao号"].unique()
    icao_embeddings = {}

    print(f"\n开始计算{len(icao_list)}个航班的轨迹嵌入...")
    for icao in icao_list:
        # 提取该航班的特征序列（按相对时间排序）
        icao_traj = preprocessed_df[preprocessed_df["icao号"] == icao].sort_values("相对时间")
        traj_features = icao_traj[IGCAN_CONFIG["traj_features"]]

        # 跳过时间步过少的航班（<2个点无法编码）
        if len(traj_features) < 2:
            print(f"警告：航班{icao}仅{len(traj_features)}个点，跳过分组")
            continue

        # 计算嵌入
        embedding = compute_traj_embedding(traj_features, transformer_model, device)
        icao_embeddings[icao] = embedding

    # 步骤2：计算所有航班间的余弦相似度（论文3.3公式2）
    valid_icaos = list(icao_embeddings.keys())
    if len(valid_icaos) < 2:
        raise ValueError("有效航班数量不足2个，无法进行相似度分组")

    # 构建嵌入矩阵：shape=(n_valid_icaos, hidden_dim)
    embedding_matrix = np.vstack([icao_embeddings[icao] for icao in valid_icaos])
    # 计算余弦相似度矩阵：shape=(n_valid_icaos, n_valid_icaos)
    sim_matrix = cosine_similarity(embedding_matrix)
    sim_df = pd.DataFrame(sim_matrix, index=valid_icaos, columns=valid_icaos)

    # 步骤3：按相似度分组（论文3.3：sim(i,j)>θ，且取Top10相似航班）
    groups_dict = {}
    group_id = 0
    used_icaos = set()  # 避免重复加入多个群体

    print(
        f"开始基于相似度分组（阈值θ={IGCAN_CONFIG['similarity_thresh']}，最大群体大小={IGCAN_CONFIG['max_group_size']}）...")
    for icao in valid_icaos:
        if icao in used_icaos:
            continue

        # 找到该航班的相似航班：sim>θ，排除自身
        sim_series = sim_df.loc[icao]
        similar_icaos = sim_series[
            (sim_series > IGCAN_CONFIG["similarity_thresh"]) &
            (sim_series.index != icao)
            ].sort_values(ascending=False).index.tolist()

        # 限制群体大小为max_group_size
        similar_icaos = similar_icaos[:IGCAN_CONFIG["max_group_size"] - 1]  # 减1是因为要包含自身
        group_icaos = [icao] + similar_icaos

        # 标记为已使用，加入群体字典
        for icao_in_group in group_icaos:
            used_icaos.add(icao_in_group)
        groups_dict[group_id] = group_icaos
        group_id += 1

    print(f"相似度分组完成：共{len(groups_dict)}个群体，覆盖{len(used_icaos)}个有效航班")
    return groups_dict, icao_embeddings


# --------------------------
# 5. 群体时序对齐统一点数（适配IGCAN群体感知模块）
# --------------------------
def unify_traj_by_group(preprocessed_df, groups_dict):
    """
    按群体进行时序对齐统一点数（同一群体时间步语义一致，论文3.5需求）
    preprocessed_df: 预处理后的DataFrame
    groups_dict: 相似度分组结果（群体字典）
    返回：统一点数后的DataFrame（含群体ID、相对时间，可直接对接IGCAN）
    """
    all_unified = []

    print(f"\n开始按群体统一点数（时间步间隔={IGCAN_CONFIG['target_time_step']}秒）...")
    for group_id, icao_list in groups_dict.items():
        # 步骤1：提取该群体所有航班的原始数据
        group_df = preprocessed_df[preprocessed_df["icao号"].isin(icao_list)].copy()

        # 步骤2：计算群体内的最大相对时间（确定统一的时间范围）
        max_relative_time = group_df["相对时间"].max()
        # 生成统一的目标相对时间序列（0→max_relative_time，步长target_time_step）
        target_relative_time = np.arange(
            start=0,
            stop=max_relative_time + IGCAN_CONFIG["target_time_step"],
            step=IGCAN_CONFIG["target_time_step"]
        )
        target_points = len(target_relative_time)  # 该群体的统一目标点数

        # 步骤3：对群体内每个航班进行插值统一点数
        for icao in icao_list:
            icao_df = group_df[group_df["icao号"] == icao].sort_values("相对时间").copy()
            original_relative_time = icao_df["相对时间"].values
            icao_features = icao_df[IGCAN_CONFIG["traj_features"]]

            # 构建统一后的DataFrame
            unified = pd.DataFrame()
            unified["icao号"] = [icao] * target_points
            unified["群体ID"] = [group_id] * target_points
            unified["相对时间"] = target_relative_time  # 时序对齐的关键：统一相对时间
            # 计算绝对时间（起飞时间+相对时间）
            takeoff_time = icao_df["时间"].min()
            unified["绝对时间"] = [takeoff_time + pd.Timedelta(seconds=t) for t in target_relative_time]

            # 对每个5维特征进行线性插值（论文3.4/3.5：保证轨迹形状不变）
            for feat in IGCAN_CONFIG["traj_features"]:
                f = interp1d(
                    x=original_relative_time,
                    y=icao_df[feat].values,
                    kind="linear",
                    fill_value="extrapolate"  # 边缘点外推（避免空值）
                )
                unified[feat] = f(target_relative_time)

            all_unified.append(unified)

    # 合并所有群体的结果
    unified_df = pd.concat(all_unified, ignore_index=True)
    print(f"统一点数完成：共{len(unified_df)}条记录，{len(groups_dict)}个群体，每个群体点数={target_points}")
    return unified_df


# --------------------------
# 6. 主流程：对接IGCAN的完整预处理
# --------------------------
def igcan_preprocess_pipeline(raw_csv_path, output_csv_path="igcan_preprocessed_traj.csv"):
    """
    IGCAN模型的完整数据预处理流水线：预处理→相似度分组→群体统一点数
    raw_csv_path: 原始ADS-B数据路径
    output_csv_path: 预处理后数据的保存路径
    返回：unified_df（可直接对接IGCAN的个体/群体感知模块）
    """
    # 步骤1：初始化Transformer模型（论文4.2参数）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transformer_model = TrajTransformerEncoder(
        input_dim=len(IGCAN_CONFIG["traj_features"]),  # 输入维度=5
        hidden_dim=IGCAN_CONFIG["transformer_hidden_dim"],
        num_layers=IGCAN_CONFIG["transformer_layers"],
        num_heads=IGCAN_CONFIG["transformer_heads"]
    ).to(device)
    print(f"使用设备：{device}，Transformer模型初始化完成")

    # 步骤2：数据预处理
    preprocessed_df = preprocess_raw_data(raw_csv_path)

    # 步骤3：相似度分组（论文3.3）
    groups_dict, icao_embeddings = similarity_based_grouping(preprocessed_df, transformer_model, device)

    # 步骤4：群体时序对齐统一点数（论文3.5需求）
    unified_df = unify_traj_by_group(preprocessed_df, groups_dict)

    # 步骤5：保存结果（含IGCAN所需的所有信息）
    unified_df.to_csv(output_csv_path, index=False, encoding="utf-8")
    print(f"\n完整预处理完成！结果保存至：{output_csv_path}")
    print(f"输出列：{unified_df.columns.tolist()}")
    print(f"群体数量：{unified_df['群体ID'].nunique()}，航班数量：{unified_df['icao号'].nunique()}")

    return unified_df


# --------------------------
# 7. 使用示例
# --------------------------
if __name__ == "__main__":
    # 替换为你的原始ADS-B数据路径
    RAW_ADSB_CSV = "raw_adsb_data.csv"
    # 替换为预处理后数据的保存路径
    OUTPUT_IGCAN_CSV = "igcan_preprocessed_traj.csv"

    # 执行IGCAN预处理流水线
    igcan_traj_df = igcan_preprocess_pipeline(
        raw_csv_path=RAW_ADSB_CSV,
        output_csv_path=OUTPUT_IGCAN_CSV
    )

    # 查看预处理结果的前5行（验证格式）
    print("\n预处理结果示例（前5行）：")
    print(igcan_traj_df[["icao号", "群体ID", "相对时间", "纬度", "经度", "气压高度", "速度", "航向"]].head())