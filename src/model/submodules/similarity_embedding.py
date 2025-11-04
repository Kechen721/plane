import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from typing import Optional, Tuple

# --------------------------
# 全局参数配置（严格匹配 paper-architecter.pdf 4.2 实验设置）
# --------------------------
EMBEDDING_CONFIG = {
    "input_dim": 5,  # 输入特征维度：paper-architecter.pdf 4.1 定义的5维轨迹特征（纬度/经度/气压高度/速度/航向）
    "hidden_dim": 512,  # Transformer隐藏层维度：paper-architecter.pdf 4.2 明确设置为512
    "num_transformer_layers": 6,  # Transformer编码器层数：paper-architecter.pdf 4.2 明确设置为6层
    "num_attention_heads": 8,  # 注意力头数：paper-architecter.pdf 4.2 明确设置为8头
    "max_time_steps": 10000  # 最大时间步：覆盖民航航班典型飞行时间（约3小时=10800秒），用于位置编码
}


class PositionalEncoding(nn.Module):
    """
    位置编码模块（PE）：对应 paper-architecter.pdf 3.4 章节
    功能：为时序轨迹特征添加时间位置信息，解决Transformer无法感知时序顺序的问题
    实现方式：论文常用的正弦余弦位置编码（避免训练额外参数）
    """

    def __init__(self, d_model: int, max_len: int = EMBEDDING_CONFIG["max_time_steps"]):
        super(PositionalEncoding, self).__init__()
        # 预计算位置编码：shape=(max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        # 正弦余弦编码公式（paper-architecter.pdf 3.4 隐含采用该方式，与Transformer原论文一致）
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))  # (d_model//2,)
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度用正弦
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度用余弦
        # 扩展维度：支持批次输入（此处预留批次维度，后续单个轨迹计算时可兼容）
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        # 注册为不可训练参数（位置编码固定，无需优化）
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：x -> 单个轨迹的时序特征，shape=(T, input_dim)，T=时间步
        输出：x_with_pe -> 添加位置编码后的特征，shape=(T, hidden_dim)
        """
        # 从输入投影后的特征维度匹配位置编码维度
        T = x.shape[0]  # 当前轨迹的时间步
        # 截取对应时间步的位置编码，与输入特征相加
        x_with_pe = x + self.pe[:, :T, :].squeeze(0)  # (T, hidden_dim)
        return x_with_pe


class TrajTransformerEncoder(nn.Module):
    """
    轨迹Transformer编码器：对应 paper-architecter.pdf 3.3 章节中 TransformerEncoder(X_i) 部分
    功能：对5维时序轨迹特征进行编码，捕捉轨迹的长程时间依赖（如起飞→爬升→巡航→降落的时序模式）
    """

    def __init__(self):
        super(TrajTransformerEncoder, self).__init__()
        # 1. 输入特征投影：将5维原始特征映射到Transformer隐藏维度（paper-architecter.pdf 隐含步骤）
        self.input_proj = nn.Linear(
            in_features=EMBEDDING_CONFIG["input_dim"],
            out_features=EMBEDDING_CONFIG["hidden_dim"]
        )
        # 2. 位置编码模块（PE）：对应 paper-architecter.pdf 3.4
        self.pos_encoder = PositionalEncoding(d_model=EMBEDDING_CONFIG["hidden_dim"])
        # 3. Transformer编码器层：按 paper-architecter.pdf 4.2 参数配置
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBEDDING_CONFIG["hidden_dim"],
            nhead=EMBEDDING_CONFIG["num_attention_heads"],
            dim_feedforward=EMBEDDING_CONFIG["hidden_dim"] * 4,  # 前馈网络维度：论文常用4倍隐藏维度
            batch_first=False,  # 输入格式：(T, hidden_dim)（单个轨迹无批次）
            activation="relu"  # 激活函数：与Transformer原论文及paper-architecter.pdf 实验设置兼容
        )
        # 4. 堆叠多层Transformer编码器
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=EMBEDDING_CONFIG["num_transformer_layers"]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：x -> 单个轨迹的原始5维特征，shape=(T, 5)，T=时间步
        输出：encoded_traj -> Transformer编码后的轨迹特征，shape=(T, hidden_dim)
        """
        # 步骤1：输入特征投影（5维→hidden_dim维）
        x_proj = self.input_proj(x)  # (T, hidden_dim)
        # 步骤2：添加位置编码（PE）：对应 paper-architecter.pdf 3.4 X_i + PE
        x_with_pe = self.pos_encoder(x_proj)  # (T, hidden_dim)
        # 步骤3：Transformer编码：捕捉时序依赖
        encoded_traj = self.transformer_encoder(x_with_pe)  # (T, hidden_dim)
        return encoded_traj


class TrajEmbeddingModel(nn.Module):
    """
    轨迹嵌入模型：完整实现 paper-architecter.pdf 公式1 e_i = AvgPool(TransformerEncoder(X_i))
    功能：输入单个轨迹，输出固定维度的嵌入向量 e_i（用于后续相似度分组的余弦相似度计算）
    """

    def __init__(self):
        super(TrajEmbeddingModel, self).__init__()
        # 1. Transformer编码器：对应公式1中的 TransformerEncoder(X_i)
        self.traj_encoder = TrajTransformerEncoder()
        # 2. 平均池化层：对应公式1中的 AvgPool（对时间步维度取平均）
        self.avg_pool = lambda x: torch.mean(x, dim=0)  # 输入(T, hidden_dim) → 输出(hidden_dim,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：x -> 单个轨迹的原始5维特征，shape=(T, 5)，T=时间步（需≥2，否则无法捕捉时序）
        输出：e_i -> 轨迹嵌入向量，shape=(hidden_dim,) = (512,)（paper-architecter.pdf 4.2 隐藏维度）
        """
        # 步骤1：Transformer编码
        encoded_traj = self.traj_encoder(x)  # (T, 512)
        # 步骤2：平均池化 → 公式1的核心操作
        e_i = self.avg_pool(encoded_traj)  # (512,)
        return e_i


def compute_single_traj_embedding(
        traj_df: pd.DataFrame,
        model: TrajEmbeddingModel,
        device: torch.device,
        feature_cols: list = ["纬度", "经度", "气压高度", "速度", "航向"]
) -> np.ndarray:
    """
    计算单个航班轨迹的嵌入向量 e_i（对接预处理后的数据，便于后续相似度分组调用）
    参数：
        traj_df: 单个航班的预处理数据，pd.DataFrame（需包含feature_cols和"相对时间"）
        model: TrajEmbeddingModel实例（已初始化）
        device: 计算设备（torch.device("cpu"/"cuda")）
        feature_cols: IGCAN 5维特征列名（paper-architecter.pdf 4.1 定义）
    返回：
        e_i_np: 轨迹嵌入向量，np.ndarray，shape=(512,)
    """
    # 1. 验证输入数据：确保是单个航班、包含必要特征、按时间排序
    if traj_df["icao号"].nunique() != 1:
        raise ValueError("traj_df 必须仅包含单个航班的轨迹数据（需通过'icao号'筛选）")
    if not set(feature_cols).issubset(traj_df.columns):
        missing_cols = set(feature_cols) - set(traj_df.columns)
        raise ValueError(f"traj_df 缺少必需的5维特征列：{missing_cols}（参考 paper-architecter.pdf 4.1）")

    # 2. 提取时序特征（按相对时间排序，确保时序一致性）
    traj_sorted = traj_df.sort_values("相对时间").reset_index(drop=True)
    traj_features = traj_sorted[feature_cols].values  # (T, 5)，T=时间步
    if traj_features.shape[0] < 2:
        raise ValueError(f"单个航班轨迹需至少2个时间步（当前{traj_features.shape[0]}个），否则无法编码时序依赖")

    # 3. 转换为Tensor并移动到目标设备
    x = torch.tensor(traj_features, dtype=torch.float32).to(device)  # (T, 5)

    # 4. 模型推理：计算嵌入向量（关闭梯度计算，节省资源）
    model.eval()
    with torch.no_grad():
        e_i = model(x)  # (512,)

    # 5. 转换为numpy数组输出（便于后续余弦相似度计算）
    e_i_np = e_i.detach().cpu().numpy()
    return e_i_np


# --------------------------
# 主函数：示例运行（验证嵌入计算流程）
# --------------------------
if __name__ == "__main__":
    # 1. 配置设备（优先GPU，无GPU则用CPU，符合 paper-architecter.pdf 4.2 GPU训练设置）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（paper-architecter.pdf 4.2 采用NVIDIA GPU）")

    # 2. 初始化轨迹嵌入模型
    embedding_model = TrajEmbeddingModel().to(device)
    print(f"\n轨迹嵌入模型结构（符合 paper-architecter.pdf 公式1）：")
    print(f"- 输入维度：{EMBEDDING_CONFIG['input_dim']}（5维轨迹特征）")
    print(
        f"- Transformer配置：{EMBEDDING_CONFIG['num_transformer_layers']}层 + {EMBEDDING_CONFIG['num_attention_heads']}头")
    print(f"- 隐藏维度：{EMBEDDING_CONFIG['hidden_dim']}（输出嵌入向量维度）")
    print(f"- 池化方式：平均池化（AvgPool，对应公式1）")

    # 3. 加载预处理后的数据（对接 data_preprocess.py 输出）
    # 注意：需根据项目目录结构调整路径（参考 paper-architecter.pdf 4.1 数据集存储逻辑）
    preprocessed_path = "../data/preprocessed/igcan_preprocessed_traj.csv"
    try:
        preprocessed_df = pd.read_csv(preprocessed_path, dtype={"icao号": str})
    except FileNotFoundError:
        raise FileNotFoundError(
            f"未找到预处理数据文件：{preprocessed_path}\n"
            "请先运行 data_preprocess.py 生成预处理数据（参考 data_preprocess.py 主函数）"
        )

    # 4. 提取单个航班的轨迹数据（示例：取第一个航班）
    sample_icao = preprocessed_df["icao号"].unique()[0]
    sample_traj_df = preprocessed_df[preprocessed_df["icao号"] == sample_icao]
    print(f"\n示例航班信息：icao号={sample_icao}，时间步数量={len(sample_traj_df)}")

    # 5. 计算该航班的轨迹嵌入向量 e_i
    sample_e_i = compute_single_traj_embedding(
        traj_df=sample_traj_df,
        model=embedding_model,
        device=device
    )

    # 6. 输出嵌入结果验证
    print(f"\n轨迹嵌入计算结果（符合 paper-architecter.pdf 公式1）：")
    print(f"- 嵌入向量维度：{sample_e_i.shape}（预期：({EMBEDDING_CONFIG['hidden_dim']},)）")
    print(f"- 嵌入向量前5个值：{sample_e_i[:5].round(4)}（用于后续相似度计算，参考 paper-architecter.pdf 3.3）")