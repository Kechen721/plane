import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from src.model.submodules.individual_perception import PositionalEncoding  # 复用个体感知模块的PE逻辑（论文3.4统一设置）

# --------------------------
# 全局参数配置（与个体感知模块统一，严格匹配 paper-architecter.pdf 4.2 实验设置）
# 依据：3.5 章节群体感知模块的 Transformer 编码器需与 3.4 个体感知模块参数一致，确保特征空间对齐
# --------------------------
GROUP_CONFIG = {
    "input_dim": 5,  # 输入特征维度：4.1 定义的5维轨迹特征（纬度/经度/气压高度/速度/航向）
    "hidden_dim": 512,  # Transformer隐藏层维度：4.2 明确设置为512
    "num_transformer_layers": 6,  # Transformer编码器层数：4.2 明确设置为6层
    "num_attention_heads": 8,  # 注意力头数：4.2 明确设置为8头
    "max_time_steps": 10000,  # 最大时间步：覆盖民航航班典型飞行时长（≈3小时=10800秒）
    "feature_cols": ["纬度", "经度", "气压高度", "速度", "航向"]  # 输入特征列：4.1 数据集定义
}


class GroupTransformerEncoder(nn.Module):
    """
    群体轨迹专用Transformer编码器：与个体感知模块的编码器结构完全一致
    依据：paper-architecter.pdf 3.5 章节，公式4中的 TransformerEncoder 与 3.4 个体模块同源，确保特征维度统一
    """

    def __init__(self):
        super(GroupTransformerEncoder, self).__init__()
        # 1. 输入特征投影：5维原始特征→Transformer隐藏维度（与个体模块一致）
        self.input_proj = nn.Linear(
            in_features=GROUP_CONFIG["input_dim"],
            out_features=GROUP_CONFIG["hidden_dim"]
        )
        # 2. 位置编码（PE）：复用个体模块的PE逻辑，确保 X_j+PE 计算方式统一（3.4 章节）
        self.pos_encoder = PositionalEncoding(
            d_model=GROUP_CONFIG["hidden_dim"],
            max_len=GROUP_CONFIG["max_time_steps"]
        )
        # 3. Transformer编码器层：参数与个体模块完全一致（4.2 实验设置）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=GROUP_CONFIG["hidden_dim"],
            nhead=GROUP_CONFIG["num_attention_heads"],
            dim_feedforward=GROUP_CONFIG["hidden_dim"] * 4,  # 前馈网络4倍隐藏层（论文常用设置）
            batch_first=True,  # 批量处理群体内多个航班：输入shape=(N, T, hidden_dim)，N=群体内航班数
            activation="relu",
            norm_first=True  # 预归一化提升训练稳定性
        )
        # 4. 堆叠多层Transformer编码器（6层，与个体模块一致）
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=GROUP_CONFIG["num_transformer_layers"]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：计算群体内单个/多个航班的 TransformerEncoder(X_j+PE)
        输入：x -> 群体内航班轨迹特征，shape=(N, T, 5) 或 (T, 5)
              - N：群体内航班数量，T：时间步（群体内所有航班T相同，源于统一点数预处理）
              - 单航班输入自动扩展为(N=1, T, 5)
        输出：encoded_traj -> 编码后的轨迹特征，shape=(N, T, hidden_dim) 或 (1, T, hidden_dim)
        依据：paper-architecter.pdf 3.5 章节公式4中的 TransformerEncoder(X_j+PE)
        """
        # 处理单航班输入（扩展批次维度N=1）
        if x.dim() == 2:  # 输入为(T, 5)时，扩展为(1, T, 5)
            x = x.unsqueeze(0)

        N, T, _ = x.shape  # N=群体内航班数，T=时间步

        # 步骤1：输入特征投影（5维→512维）
        x_proj = self.input_proj(x)  # shape=(N, T, 512)
        # 步骤2：添加位置编码（实现 X_j+PE）：对每个航班的每个时间步添加PE（3.4 章节逻辑）
        x_with_pe = []
        for i in range(N):
            # 单个航班的PE添加：shape=(T, 512)
            pe_single = self.pos_encoder(x_proj[i])  # 调用个体模块的PE逻辑
            x_with_pe.append(pe_single)
        x_with_pe = torch.stack(x_with_pe, dim=0)  # 堆叠为群体批次：shape=(N, T, 512)

        # 步骤3：Transformer编码（计算每个航班的编码特征）
        encoded_traj = self.transformer_encoder(x_with_pe)  # shape=(N, T, 512)
        return encoded_traj


class GroupPerception(nn.Module):
    """
    群体感知模块：完整实现 paper-architecter.pdf 3.5 章节与公式4 \( Z_g = \frac{1}{|G_i|}\sum_{j \in G_i} \text{TransformerEncoder}(X_j+PE) \)
    功能：聚合群体内所有航班的编码特征，生成反映群体共性的轨迹模式 Z_g
    """

    def __init__(self):
        super(GroupPerception, self).__init__()
        # 群体轨迹编码器：与个体感知模块结构一致（3.5 章节要求）
        self.group_encoder = GroupTransformerEncoder()

    def forward(self, group_traj: torch.Tensor) -> torch.Tensor:
        """
        前向传播：实现公式4的群体特征聚合
        输入：group_traj -> 群体内所有航班的轨迹特征，shape=(N, T, 5)
              - N：群体大小（|G_i|），T：时间步（群体内所有航班T相同）
        输出：Z_g -> 群体共性特征，shape=(T, hidden_dim) = (T, 512)
        依据：paper-architecter.pdf 3.5 章节公式4
        """
        # 步骤1：计算群体内每个航班的 TransformerEncoder(X_j+PE)（公式4求和项内的核心）
        encoded_group = self.group_encoder(group_traj)  # shape=(N, T, 512)

        # 步骤2：群体特征平均聚合（公式4的 1/|G_i| * sum）
        Z_g = torch.mean(encoded_group, dim=0)  # 在航班数量维度N上求平均，shape=(T, 512)

        return Z_g


def load_group_traj_data(
        preprocessed_df: pd.DataFrame,
        group_icaos: List[str],
        feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, int, int]:
    """
    加载单个群体的轨迹数据（对接 similarity_grouping.py 输出的群体字典与 data_preprocess.py 预处理数据）
    依据：3.5 章节要求，群体内轨迹需时序对齐（时间步T相同），源于统一点数预处理
    """
    # 默认特征列：使用全局配置的5维特征（4.1 定义）
    if feature_cols is None:
        feature_cols = GROUP_CONFIG["feature_cols"]

    # 1. 提取群体内所有航班的轨迹数据
    group_traj_list = []
    time_steps = None  # 记录群体内统一的时间步数量
    for icao in group_icaos:
        # 提取单个航班的轨迹（按相对时间排序，确保时序一致）
        icao_traj = preprocessed_df[preprocessed_df["icao号"] == icao].sort_values("相对时间").reset_index(drop=True)

        # 验证航班轨迹完整性
        missing_cols = set(feature_cols) - set(icao_traj.columns)
        if missing_cols:
            raise ValueError(f"航班 {icao} 缺少群体感知必需特征：{missing_cols}（4.1 章节定义）")
        # 关键修改：时间步需≥3（2个时间点无法生成有效轨迹，与预处理逻辑一致）
        if len(icao_traj) < 3:
            raise ValueError(f"航班 {icao} 时间步不足（{len(icao_traj)}个），需≥3个以捕捉时序依赖（3.5 章节隐含要求）")

        # 验证群体内时间步统一（源于统一点数预处理，确保平均聚合有效）
        if time_steps is None:
            time_steps = len(icao_traj)
        else:
            if len(icao_traj) != time_steps:
                raise ValueError(
                    f"群体内航班时间步不一致：航班 {icao} 为{len(icao_traj)}个，其他为{time_steps}个\n"
                    "依据：3.5 章节群体感知需时序对齐，需先运行统一点数预处理（参考群体时序对齐模块）"
                )

        # 提取5维特征并添加到群体列表
        group_traj_list.append(icao_traj[feature_cols].values)  # 每个元素shape=(T, 5)

    # 2. 转换为群体特征矩阵
    group_traj = np.stack(group_traj_list, axis=0)  # shape=(N, T, 5)，N=群体大小
    N = group_traj.shape[0]  # 群体大小 |G_i|

    print(f"群体轨迹数据加载完成：群体大小N={N}，时间步T={time_steps}，特征维度={group_traj.shape[2]}（5维，4.1 定义）")
    return group_traj, N, time_steps


def compute_group_feature(
        preprocessed_df: pd.DataFrame,
        group_icaos: List[str],
        model: GroupPerception,
        device: torch.device,
        feature_cols: Optional[List[str]] = None
) -> Tuple[torch.Tensor, int, int]:
    """
    计算单个群体的共性特征 Z_g（公式4输出）
    依据：paper-architecter.pdf 3.5 章节，输入为群体内所有航班轨迹，输出为群体平均特征
    """
    # 步骤1：加载群体轨迹数据
    group_traj_np, group_size, time_steps = load_group_traj_data(
        preprocessed_df=preprocessed_df,
        group_icaos=group_icaos,
        feature_cols=feature_cols
    )

    # 步骤2：转换为Tensor并移动到目标设备
    group_traj = torch.tensor(group_traj_np, dtype=torch.float32).to(device)  # shape=(N, T, 5)

    # 步骤3：模型推理（计算 Z_g）
    model.eval()
    with torch.no_grad():
        Z_g = model(group_traj)  # shape=(T, 512)，对应公式4输出

    return Z_g, group_size, time_steps


# --------------------------
# 主函数：示例验证群体感知模块功能
# 依据：paper-architecter.pdf 3.5 章节，验证公式4的输出正确性
# --------------------------
if __name__ == "__main__":
    # 1. 设备配置（优先GPU，符合 4.2 章节 NVIDIA GPU 实验环境）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（依据 4.2 章节实验环境配置）")

    # 2. 初始化群体感知模块
    group_model = GroupPerception().to(device)
    print(f"\n群体感知模块初始化完成（对应 3.5 章节与公式4）：")
    print(f"- 核心逻辑：群体轨迹→每个航班 TransformerEncoder(X_j+PE)→平均聚合→Z_g（公式4）")
    print(f"- Transformer配置：{GROUP_CONFIG['num_transformer_layers']}层 + {GROUP_CONFIG['num_attention_heads']}头")
    print(f"- 输入要求：群体内航班轨迹时序对齐（时间步T相同），特征维度={GROUP_CONFIG['input_dim']}（5维）")
    print(f"- 输出 Z_g 维度：T×{GROUP_CONFIG['hidden_dim']}（T=时间步，512=隐藏维度）")

    # 3. 加载依赖数据（预处理轨迹数据 + 群体分组结果）
    # 3.1 加载预处理数据（对接 data_preprocess.py 输出）
    preprocessed_path = "../data/preprocessed/igcan_preprocessed_traj.csv"
    try:
        preprocessed_df = pd.read_csv(preprocessed_path, dtype={"icao号": str})
    except FileNotFoundError:
        raise FileNotFoundError(
            f"预处理数据文件未找到：{preprocessed_path}\n"
            "需先运行 data_preprocess.py 生成符合 4.1 章节要求的时序对齐数据"
        )
    # 3.2 加载群体分组结果（对接 similarity_grouping.py 输出）
    group_result_path = "../data/preprocessed/igcan_groups.csv"
    try:
        group_df = pd.read_csv(group_result_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"群体分组结果文件未找到：{group_result_path}\n"
            "需先运行 similarity_grouping.py 生成符合 3.3 章节要求的群体字典"
        )

    # 4. 选择示例群体（取第一个包含≥1个航班的群体）
    sample_group_row = group_df.iloc[0]
    sample_group_id = sample_group_row["群体ID"]
    sample_group_icaos = sample_group_row["icao号列表"].split(",")  # 群体内icao号列表
    print(f"\n示例群体信息（用于验证）：")
    print(f"- 群体ID：{sample_group_id}")
    print(f"- 群体内航班数量：{len(sample_group_icaos)}（|G_i|={len(sample_group_icaos)}）")
    print(f"- 群体内航班icao号：{sample_group_icaos}")

    # 5. 计算群体特征 Z_g（公式4输出）
    sample_Zg, sample_group_size, sample_time_steps = compute_group_feature(
        preprocessed_df=preprocessed_df,
        group_icaos=sample_group_icaos,
        model=group_model,
        device=device
    )

    # 6. 输出验证结果
    print(f"\n群体特征 Z_g 计算结果（验证公式4）：")
    print(f"- 群体大小 |G_i|：{sample_group_size}（公式4中的分母）")
    print(f"- 时间步 T：{sample_time_steps}")
    print(f"- Z_g 形状：{sample_Zg.shape}（预期：(T, {GROUP_CONFIG['hidden_dim']}) = ({sample_time_steps}, 512)）")
    print(f"- Z_g 前2个时间步的前5维值：\n{sample_Zg[:2, :5].cpu().numpy().round(4)}")
    print(f"\n群体感知模块功能验证完成！Z_g 可直接用于后续交叉感知注意力网络（3.6 章节）")