import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from typing import Optional, Tuple, List
from src.model.submodules.individual_perception import IndividualPerception, compute_individual_feature
from src.model.submodules.group_perception import GroupPerception, compute_group_feature

# --------------------------
# 全局参数配置（与个体/群体模块统一，严格匹配 paper-architecter.pdf 4.2 实验设置）
# 依据：3.6 章节交叉注意力需与前序模块特征维度对齐，确保矩阵运算合法
# --------------------------
CROSS_ATTENTION_CONFIG = {
    "hidden_dim": 512,  # 特征隐藏维度：4.2 明确设置为512（与 Zi/Zg 维度一致）
    "num_attention_heads": 8,  # 注意力头数：4.2 明确设置为8头
    "dropout": 0.1,  # dropout 概率：论文隐含的正则化设置（提升泛化性）
    "epsilon": 1e-9  # 数值稳定性参数：避免 softmax 计算时分母为0
}
# 单个注意力头的维度（dk = hidden_dim / num_attention_heads，确保整除）
assert CROSS_ATTENTION_CONFIG["hidden_dim"] % CROSS_ATTENTION_CONFIG["num_attention_heads"] == 0, \
    "hidden_dim 必须能被 num_attention_heads 整除（4.2 实验设置满足 512÷8=64）"
CROSS_ATTENTION_CONFIG["head_dim"] = CROSS_ATTENTION_CONFIG["hidden_dim"] // CROSS_ATTENTION_CONFIG[
    "num_attention_heads"]


class SingleCrossAttentionHead(nn.Module):
    """
    单个交叉注意力头：实现 paper-architecter.pdf 3.6 公式5 \( \text{CrossAttention}(Q,K,V) = \text{softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right) V \)
    功能：单头层面计算“个体特征（Q）”与“群体特征（K/V）”的关联权重，捕捉个体对群体的依赖关系
    """

    def __init__(self):
        super(SingleCrossAttentionHead, self).__init__()
        # 线性投影层：将 Q/K/V 投影到单个头的维度（dk=64）
        # 依据：Transformer 多头注意力标准流程，确保每个头独立学习不同关联模式
        self.q_proj = nn.Linear(
            in_features=CROSS_ATTENTION_CONFIG["hidden_dim"],
            out_features=CROSS_ATTENTION_CONFIG["head_dim"]
        )
        self.k_proj = nn.Linear(
            in_features=CROSS_ATTENTION_CONFIG["hidden_dim"],
            out_features=CROSS_ATTENTION_CONFIG["head_dim"]
        )
        self.v_proj = nn.Linear(
            in_features=CROSS_ATTENTION_CONFIG["hidden_dim"],
            out_features=CROSS_ATTENTION_CONFIG["head_dim"]
        )
        # dropout 层：论文隐含的正则化设置（减少过拟合）
        self.dropout = nn.Dropout(p=CROSS_ATTENTION_CONFIG["dropout"])

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        前向传播：实现公式5的单头交叉注意力计算
        输入：
            Q: 个体特征 Zi，shape=(T, hidden_dim) = (T, 512)（3.6 章节定义 Q=Zi）
            K: 群体特征 Zg，shape=(T, hidden_dim) = (T, 512)（3.6 章节定义 K=Zg）
            V: 群体特征 Zg，shape=(T, hidden_dim) = (T, 512)（3.6 章节定义 V=Zg）
        输出：
            head_output: 单头交叉注意力结果，shape=(T, head_dim) = (T, 64)
        """
        T = Q.shape[0]  # 时间步（Zi与Zg时间步一致，源于统一点数预处理）

        # 步骤1：Q/K/V 投影到单头维度（512→64）
        q_proj = self.q_proj(Q)  # shape=(T, 64)
        k_proj = self.k_proj(K)  # shape=(T, 64)
        v_proj = self.v_proj(V)  # shape=(T, 64)

        # 步骤2：计算注意力分数（QK^T / √dk）：公式5的核心相似度计算
        attn_scores = torch.matmul(q_proj, k_proj.transpose(-2, -1))  # shape=(T, T)
        attn_scores = attn_scores / torch.sqrt(
            torch.tensor(CROSS_ATTENTION_CONFIG["head_dim"], dtype=torch.float32, device=attn_scores.device))

        # 步骤3：softmax 归一化（添加 epsilon 确保数值稳定）
        attn_weights = F.softmax(attn_scores + CROSS_ATTENTION_CONFIG["epsilon"], dim=-1)  # shape=(T, T)
        # 步骤4：dropout 正则化
        attn_weights = self.dropout(attn_weights)

        # 步骤5：权重加权 V（得到单头输出）：公式5的最终计算
        head_output = torch.matmul(attn_weights, v_proj)  # shape=(T, 64)
        return head_output


class MultiHeadCrossAttention(nn.Module):
    """
    多头交叉注意力：实现 paper-architecter.pdf 3.6 公式6 \( F_i = \text{MultiHeadCrossAttention}(Z_i,Z_g,Z_g) \)
    功能：融合多个单头交叉注意力结果，捕捉个体与群体的多维度关联模式
    """

    def __init__(self):
        super(MultiHeadCrossAttention, self).__init__()
        # 1. 初始化多个单头交叉注意力（数量=num_attention_heads=8）
        self.attention_heads = nn.ModuleList(
            [SingleCrossAttentionHead() for _ in range(CROSS_ATTENTION_CONFIG["num_attention_heads"])])

        # 2. 输出线性投影层：将多头拼接后的特征映射回 hidden_dim（8×64=512）
        # 依据：公式6需输出与 Zi/Zg 维度一致的 Fi（T×512），确保后续 MLP 输入兼容
        self.output_proj = nn.Linear(
            in_features=CROSS_ATTENTION_CONFIG["hidden_dim"],  # 8×64=512
            out_features=CROSS_ATTENTION_CONFIG["hidden_dim"]
        )
        # 3. 输出 dropout 层：正则化设置
        self.output_dropout = nn.Dropout(p=CROSS_ATTENTION_CONFIG["dropout"])

    def forward(self, Z_i: torch.Tensor, Z_g: torch.Tensor) -> torch.Tensor:
        """
        前向传播：实现公式6的多头交叉注意力计算
        输入：
            Z_i: 个体特征（Q），shape=(T, hidden_dim) = (T, 512)（3.6 章节定义）
            Z_g: 群体特征（K/V），shape=(T, hidden_dim) = (T, 512)（3.6 章节定义）
        输出：
            F_i: 个体-群体交叉融合特征，shape=(T, hidden_dim) = (T, 512)（公式6输出）
        """
        # 步骤1：验证输入维度（Zi与Zg时间步必须一致，源于统一点数预处理）
        assert Z_i.shape[0] == Z_g.shape[0], \
            f"个体特征 Zi（时间步t_i）与群体特征 Zg（时间步t_g）时间步不一致\n" \
            "依据：3.6 章节交叉注意力需时序对齐，需确保统一点数预处理正确"
        T = Z_i.shape[0]

        # 步骤2：计算所有单头输出并拼接
        head_outputs = []
        for head in self.attention_heads:
            head_out = head(Q=Z_i, K=Z_g, V=Z_g)  # 每个头输出 shape=(T, 64)
            head_outputs.append(head_out)
        # 拼接所有头：shape=(T, 8×64) = (T, 512)
        multi_head_out = torch.cat(head_outputs, dim=-1)

        # 步骤3：输出投影（确保维度与输入一致）
        F_i = self.output_proj(multi_head_out)  # shape=(T, 512)
        # 步骤4：输出 dropout 正则化
        F_i = self.output_dropout(F_i)

        return F_i


class CrossPerceptionAttention(nn.Module):
    """
    交叉感知注意力模块：完整封装公式5-6，提供“Zi/Zg输入→Fi输出”的端到端接口
    依据：paper-architecter.pdf 3.6 章节，作为 IGCAN 模型的核心融合模块
    """

    def __init__(self):
        super(CrossPerceptionAttention, self).__init__()
        # 多头交叉注意力核心组件（公式6实现）
        self.multi_head_cross_attn = MultiHeadCrossAttention()

    def forward(self, Z_i: torch.Tensor, Z_g: torch.Tensor) -> torch.Tensor:
        """
        前向传播：直接调用多头交叉注意力，输出融合特征 Fi
        输入/输出与 MultiHeadCrossAttention 一致，符合公式6定义
        """
        F_i = self.multi_head_cross_attn(Z_i=Z_i, Z_g=Z_g)
        return F_i


def compute_cross_perception_feature(
        preprocessed_df: pd.DataFrame,
        group_df: pd.DataFrame,
        icao: str,
        cross_attn_model: CrossPerceptionAttention,
        individual_model: IndividualPerception,
        group_model: GroupPerception,
        device: torch.device,
        feature_cols: Optional[List[str]] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    对接前序模块，完整计算交叉感知特征 Fi（公式6输出）
    流程：加载个体轨迹→计算 Zi → 加载群体轨迹→计算 Zg → 交叉注意力融合→输出 Fi
    """
    # 默认特征列（与个体/群体模块统一，4.1 章节定义的5维特征）
    if feature_cols is None:
        feature_cols = ["纬度", "经度", "气压高度", "速度", "航向"]

    # 步骤1：找到当前个体所属的群体（对接 similarity_grouping.py 输出的群体结果）
    group_row = None
    for _, row in group_df.iterrows():
        group_icaos = row["icao号列表"].split(",")
        if icao in group_icaos:
            group_row = row
            break
    if group_row is None:
        raise ValueError(f"航班 {icao} 未找到所属群体（需先运行 similarity_grouping.py 完成分组）")
    group_icaos = group_row["icao号列表"].split(",")  # 个体所属群体的所有航班icao

    # 步骤2：计算个体特征 Zi（调用 individual_perception.py 模块，公式3输出）
    icao_traj_df = preprocessed_df[preprocessed_df["icao号"] == icao].sort_values("相对时间")
    Z_i = compute_individual_feature(
        traj_df=icao_traj_df,
        model=individual_model,
        device=device,
        feature_cols=feature_cols
    )  # shape=(T, 512)

    # 步骤3：计算群体特征 Zg（调用 group_perception.py 模块，公式4输出）
    Z_g, group_size, _ = compute_group_feature(
        preprocessed_df=preprocessed_df,
        group_icaos=group_icaos,
        model=group_model,
        device=device,
        feature_cols=feature_cols
    )  # shape=(T, 512)

    # 步骤4：计算交叉感知特征 Fi（公式6输出）
    cross_attn_model.eval()
    with torch.no_grad():
        F_i = cross_attn_model(Z_i=Z_i, Z_g=Z_g)  # shape=(T, 512)

    print(f"交叉感知特征 Fi 计算完成：icao={icao}，群体大小={group_size}，时间步={Z_i.shape[0]}，Fi维度={F_i.shape}")
    return F_i, Z_i, Z_g


# --------------------------
# 主函数：示例验证交叉感知注意力模块功能
# 依据：paper-architecter.pdf 3.6 章节，验证公式5-6的输出正确性
# --------------------------
if __name__ == "__main__":
    # 1. 设备配置（优先GPU，符合 4.2 章节 NVIDIA GPU 实验环境）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（依据 4.2 章节实验环境配置）")

    # 2. 初始化核心模块（交叉感知+个体+群体，确保参数统一）
    cross_attn_model = CrossPerceptionAttention().to(device)
    individual_model = IndividualPerception().to(device)
    group_model = GroupPerception().to(device)
    print(f"\n交叉感知注意力模块初始化完成（对应 3.6 章节与公式5-6）：")
    print(f"- 核心逻辑：Zi（Q）+ Zg（K/V）→ 多头交叉注意力→ Fi（公式6）")
    print(
        f"- 注意力配置：{CROSS_ATTENTION_CONFIG['num_attention_heads']}头，单头维度={CROSS_ATTENTION_CONFIG['head_dim']}")
    print(f"- 输入要求：Zi/Zg 维度均为 (T, {CROSS_ATTENTION_CONFIG['hidden_dim']})，时间步T一致")
    print(f"- 输出 Fi 维度：(T, {CROSS_ATTENTION_CONFIG['hidden_dim']})（用于后续 MLP 异常预测）")

    # 3. 加载依赖数据（预处理轨迹+群体分组结果）
    # 3.1 预处理数据（对接 data_preprocess.py）
    preprocessed_path = "../data/preprocessed/igcan_preprocessed_traj.csv"
    try:
        preprocessed_df = pd.read_csv(preprocessed_path, dtype={"icao号": str})
    except FileNotFoundError:
        raise FileNotFoundError(f"预处理数据缺失：{preprocessed_path}（需先运行 data_preprocess.py）")
    # 3.2 群体分组结果（对接 similarity_grouping.py）
    group_result_path = "../data/preprocessed/igcan_groups.csv"
    try:
        group_df = pd.read_csv(group_result_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"群体分组结果缺失：{group_result_path}（需先运行 similarity_grouping.py）")

    # 4. 选择示例航班（取第一个有效航班）
    sample_icao = preprocessed_df["icao号"].unique()[0]
    print(f"\n示例航班信息：icao={sample_icao}")

    # 5. 完整计算 Fi（公式6输出）
    sample_Fi, sample_Zi, sample_Zg = compute_cross_perception_feature(
        preprocessed_df=preprocessed_df,
        group_df=group_df,
        icao=sample_icao,
        cross_attn_model=cross_attn_model,
        individual_model=individual_model,
        group_model=group_model,
        device=device
    )

    # 6. 输出验证结果
    print(f"\n交叉感知特征 Fi 验证结果（公式6）：")
    print(f"- Zi 形状：{sample_Zi.shape}（个体特征，符合公式3）")
    print(f"- Zg 形状：{sample_Zg.shape}（群体特征，符合公式4）")
    print(f"- Fi 形状：{sample_Fi.shape}（预期：与 Zi/Zg 时间步一致，维度={CROSS_ATTENTION_CONFIG['hidden_dim']}）")
    print(f"- Fi 前2个时间步的前5维值：\n{sample_Fi[:2, :5].cpu().numpy().round(4)}")
    print(f"\n交叉感知注意力模块功能验证完成！Fi 可直接输入 MLP 计算异常概率（公式7）")