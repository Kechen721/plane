import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from typing import Dict, List, Tuple,Optional
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# 关键修改1：导入配置文件，使用动态max_len（不再硬编码10000）
# 依据：paper-architecter.pdf 4.2章节未固定时间步，需适配实际数据长度
# --------------------------
from src.train_val.config import igcan_config  # 导入全局配置
from src.data_processing.dataset import IGCAN_DATA_CONFIG  # 轨迹特征列名


# --------------------------
# 关键修改2：调整位置编码模块，使用配置的max_len
# --------------------------
class PositionalEncoding(nn.Module):
    """位置编码模块：适配动态max_len，避免固定10000导致的长度不匹配"""

    def __init__(self, d_model: int, max_len: int = igcan_config.model["pos_encoding_max_len"]):
        super().__init__()
        self.max_len = max_len  # 从配置读取max_len（可在config.py中调整）
        self.pos_emb = nn.Embedding(self.max_len, d_model)
        self.register_buffer("pos_indices", torch.arange(self.max_len, dtype=torch.long))

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """生成位置编码：若seq_len>max_len，自动截断到max_len（取后max_len个位置）"""
        if seq_len > self.max_len:
            # 截断位置索引：保留最后max_len个位置（近期轨迹信息更重要，符合时序逻辑）
            pos_idx = self.pos_indices[-self.max_len:].unsqueeze(0).to(device)
            warnings.warn(f"轨迹时间步{seq_len}超过位置编码最大长度{self.max_len}，已截断到{self.max_len}个时间步")
        else:
            pos_idx = self.pos_indices[:seq_len].unsqueeze(0).to(device)
        return self.pos_emb(pos_idx)


class TrajectoryEmbedding(nn.Module):
    """轨迹嵌入模型：计算论文3.3章节的e_i = AvgPool(TransformerEncoder(X_i + PE))"""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)  # 5维→hidden_dim
        self.pos_encoding = PositionalEncoding(d_model=hidden_dim)  # 使用调整后的位置编码
        # Transformer编码器（与IGCAN个体感知模块一致，确保嵌入逻辑统一）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=igcan_config.model["transformer_heads"],
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            activation="relu",
            dropout=igcan_config.model["dropout_rate"]
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)  # 简化为2层，加速相似度计算

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        """
        输入：traj → (1, T, 5)（单航班轨迹，T=时间步）
        输出：embedding → (1, hidden_dim)（轨迹嵌入e_i）
        """
        batch_size, T, _ = traj.shape

        # 关键修改3：轨迹截断（若T>max_len，保留最后max_len个时间步）
        max_len = self.pos_encoding.max_len
        if T > max_len:
            traj = traj[:, -max_len:, :]  # 取后max_len个时间步（近期数据对相似度更关键）
            T = max_len  # 更新截断后的时间步

        # 输入投影+位置编码
        traj_proj = self.input_proj(traj)  # (1, T, hidden_dim)
        pos_enc = self.pos_encoding(seq_len=T, device=traj.device)  # (1, T, hidden_dim)
        traj_with_pe = traj_proj + pos_enc

        # Transformer编码+平均池化（生成e_i）
        traj_enc = self.transformer(traj_with_pe)  # (1, T, hidden_dim)
        embedding = torch.mean(traj_enc, dim=1)  # (1, hidden_dim)，对应公式e_i
        return embedding


def load_preprocessed_data(data_path: str = igcan_config.data["preprocessed_data_path"]) -> pd.DataFrame:
    """加载预处理轨迹数据（从config读取路径，统一配置）"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"预处理数据文件未找到：{data_path}\n"
            "需先执行 data_preprocess.py 生成（paper-architecter.pdf 4.1章节）"
        )
    df = pd.read_csv(data_path, dtype={"icao号": str})
    print(f"加载预处理数据完成：共{len(df)}条记录，{df['icao号'].nunique()}个有效航班")
    return df


def get_single_traj(df: pd.DataFrame, icao: str, max_len: int) -> Optional[torch.Tensor]:
    """
    关键修改4：获取单航班轨迹时，先截断长轨迹，避免后续嵌入计算报错
    参数：
        df：预处理数据
        icao：航班号
        max_len：位置编码最大长度（从配置读取）
    返回：截断后的轨迹Tensor（若有效），否则返回None
    """
    # 提取该航班的轨迹（按相对时间排序）
    traj_df = df[df["icao号"] == icao].sort_values("相对时间").reset_index(drop=True)
    if len(traj_df) < 2:  # 时间步不足2，无法生成有效嵌入
        print(f"跳过航班 {icao}：仅{len(traj_df)}个时间步，无法生成有效嵌入（需≥2个）")
        return None

    # 提取5维特征
    traj_np = traj_df[IGCAN_DATA_CONFIG["traj_feature_cols"]].values  # (T, 5)
    # 截断长轨迹（提前截断，避免Tensor维度不匹配）
    if len(traj_np) > max_len:
        traj_np = traj_np[-max_len:, :]  # 取后max_len个时间步
        print(f"航班 {icao} 轨迹截断：{len(traj_np) + (len(traj_df) - len(traj_np))}→{len(traj_np)}个时间步")

    # 转换为Tensor并扩展批次维度
    traj_tensor = torch.tensor(traj_np, dtype=torch.float32).unsqueeze(0)  # (1, T, 5)
    return traj_tensor


def compute_similarity_matrix(
        embedding_model: TrajectoryEmbedding,
        icao_list: List[str],
        df: pd.DataFrame,
        device: torch.device
) -> Tuple[np.ndarray, Dict[int, str]]:
    """计算航班轨迹嵌入的余弦相似度矩阵（paper-architecter.pdf 3.3章节 sim(i,j)）"""
    max_len = embedding_model.pos_encoding.max_len
    embeddings = []
    valid_icao_map = {}  # 有效航班索引→icao号映射（排除无效航班）

    # 批量计算所有航班的嵌入
    print("\n" + "=" * 50)
    print("开始计算航班轨迹嵌入（paper-architecter.pdf 3.3章节 e_i）")
    print("=" * 50)
    for idx, icao in tqdm(enumerate(icao_list), total=len(icao_list), desc="计算嵌入"):
        # 获取截断后的单航班轨迹
        traj = get_single_traj(df, icao, max_len)
        if traj is None:
            continue

        # 计算嵌入（无梯度计算，加速）
        with torch.no_grad():
            embedding = embedding_model(traj.to(device))  # (1, hidden_dim)
        embeddings.append(embedding.cpu().numpy())
        valid_icao_map[len(valid_icao_map)] = icao  # 记录有效航班

    if len(embeddings) < 2:
        raise ValueError("有效航班数量不足2，无法计算相似度矩阵")

    # 计算余弦相似度矩阵（sim(i,j) = cos(e_i, e_j)）
    embeddings_np = np.concatenate(embeddings, axis=0)  # (N, hidden_dim)，N=有效航班数
    similarity_matrix = F.cosine_similarity(
        torch.tensor(embeddings_np).unsqueeze(1),
        torch.tensor(embeddings_np).unsqueeze(0),
        dim=-1
    ).numpy()  # (N, N)

    print(f"\n相似度矩阵计算完成：有效航班数={len(valid_icao_map)}，矩阵维度={similarity_matrix.shape}")
    return similarity_matrix, valid_icao_map


def group_by_similarity(
        similarity_matrix: np.ndarray,
        valid_icao_map: Dict[int, str],
        threshold: float = igcan_config.model["similarity_thresh"]
) -> pd.DataFrame:
    group_results = []
    N = len(valid_icao_map)
    group_id_counter = 0
    icao_to_group = {}  # 记录每个icao的群体ID，避免重复

    print("\n" + "=" * 50)
    print(f"按相似度分组（阈值θ={threshold}，确保群体包含多个成员）")
    print("=" * 50)

    for i in range(N):
        icao_i = valid_icao_map[i].strip()  # 去空格，确保格式干净
        print(f"处理 icao={icao_i}（索引{i}）")  # 调试：打印当前处理的icao

        if icao_i in icao_to_group:
            # 已分组：从现有结果中获取群体成员
            group_id = icao_to_group[icao_i]
            # 遍历已保存的结果，找到对应群体的成员列表
            similar_icaos = []
            for item in group_results:
                if item["群体ID"] == group_id:
                    similar_icaos = [x.strip() for x in item["icao号列表"].split(",")]
                    break
            print(f"  → 已在群体{group_id}，成员：{similar_icaos}")  # 调试：打印现有群体

        else:
            # 新群体：创建并添加成员
            group_id = group_id_counter
            group_id_counter += 1

            # 1. 找到所有相似航班（排除自身）
            similar_indices = np.where((similarity_matrix[i] > threshold) & (np.arange(N) != i))[0]
            similar_icaos_other = [valid_icao_map[j].strip() for j in similar_indices]  # 相似航班列表
            print(f"  → 找到相似航班：{similar_icaos_other}")  # 调试：打印相似航班

            # 2. 关键修复：群体成员 = 当前航班 + 相似航班（确保自身在列表中）
            similar_icaos = [icao_i] + similar_icaos_other  # 自身永远在第一个
            # 3. 限制群体大小（若超过max_group_size，保留前N个）
            max_group_size = igcan_config.model["max_group_size"]
            if len(similar_icaos) > max_group_size:
                similar_icaos = similar_icaos[:max_group_size]
                print(f"  → 群体超大小，截断为：{similar_icaos}")  # 调试：打印截断后列表

            # 4. 记录所有成员的群体ID
            for icao_j in similar_icaos:
                icao_to_group[icao_j] = group_id  # 所有成员都指向当前群体ID
            print(f"  → 新群体{group_id}，成员：{similar_icaos}")  # 调试：打印新群体

        # 5. 保存当前航班的分组结果（确保列名是“icao号列表”）
        group_results.append({
            "群体ID": group_id,
            "icao号": icao_i,
            "icao号列表": ",".join(similar_icaos),  # 存储完整成员列表
            "群体大小": len(similar_icaos)
        })

    # 去重（每个icao只保留一条记录）
    group_df = pd.DataFrame(group_results).drop_duplicates(subset=["icao号"]).reset_index(drop=True)
    # 保存并打印统计
    save_path = igcan_config.data["group_result_path"]
    print(f"\n⚠️  新群体文件保存到：{save_path}")  # 打印保存路径
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    group_df.to_csv(save_path, index=False, encoding="utf-8")
    print(f"分组完成：总群体数={group_df['群体ID'].nunique()}，总个体数={len(group_df)}")
    return group_df

# --------------------------
# 主函数：完整相似度分组流程
# --------------------------
def main():
    # 1. 设备配置（优先GPU，符合论文4.2章节）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（论文4.2采用GPU加速计算）")

    # 2. 初始化轨迹嵌入模型（参数与IGCAN统一，确保嵌入逻辑一致）
    embedding_model = TrajectoryEmbedding(
        input_dim=igcan_config.model["input_feature_dim"],  # 5维
        hidden_dim=igcan_config.model["transformer_hidden_dim"]  # 512
    ).to(device)
    print(f"\n轨迹嵌入模型初始化完成（用于计算e_i，参考公式1）")

    # 3. 加载数据+计算相似度矩阵
    df = load_preprocessed_data()
    icao_list = df["icao号"].unique()  # 所有航班号
    similarity_matrix, valid_icao_map = compute_similarity_matrix(
        embedding_model=embedding_model,
        icao_list=icao_list,
        df=df,
        device=device
    )

    # 4. 按相似度分组并保存结果
    group_df = group_by_similarity(similarity_matrix, valid_icao_map)

    print(f"\n" + "=" * 60)
    print("相似度分组流程全部完成（paper-architecter.pdf 3.3章节）")
    print(f"输出文件：{igcan_config.data['group_result_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()