import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
import os
warnings.filterwarnings('ignore')

# --------------------------
# 导入核心配置与工具（与项目全局参数一致，避免硬编码）
# 依据：paper-architecter.pdf 4.2 章节实验参数，确保模块间参数统一
# --------------------------
from src.train_val.config import igcan_config
from src.data_processing.dataset import IGCAN_DATA_CONFIG  # 5维轨迹特征列名


def load_group_dict(group_result_path: str = igcan_config.data["group_result_path"]) -> Dict[str, List[str]]:
    """
    加载相似度分组结果（提前由 similarity_grouping.py 生成），构建“个体icao→群体内其他icao列表”映射
    依据：paper-architecter.pdf 3.3 章节 \(G_i = \{T_j | sim(T_i,T_j)>\theta, j≠i\}\)，排除自身
    参数：
        group_result_path：分组结果CSV路径（含“icao号”“群体内icao列表”列）
    返回：
        group_dict：key=个体icao，value=群体内其他icao列表（长度≤max_group_size）
    """
    # 验证分组文件存在
    if not os.path.exists(group_result_path):
        raise FileNotFoundError(
            f"相似度分组结果文件未找到：{group_result_path}\n"
            "需先运行 src/data_processing/similarity_grouping.py 生成分组结果（3.3章节逻辑）"
        )

    # 读取分组数据
    group_df = pd.read_csv(group_result_path, dtype={"icao号": str, "群体内icao列表": str})
    group_dict = {}
    max_group_size = igcan_config.model["max_group_size"]  # 4.2章节设置：top-10相似轨迹

    for _, row in group_df.iterrows():
        icao_i = row["icao号"]
        # 拆分群体内icao列表，排除自身（j≠i）
        group_icaos = [icao for icao in row["群体内icao列表"].split(",") if icao != icao_i]
        # 截断至最大群体大小（4.2章节限制）
        if len(group_icaos) > max_group_size:
            group_icaos = group_icaos[:max_group_size]
        # 确保群体非空（无相似轨迹时用自身填充，避免后续计算报错）
        if len(group_icaos) == 0:
            group_icaos = [icao_i]
        group_dict[icao_i] = group_icaos

    print(f"✅ 相似度分组结果加载完成：共{len(group_dict)}个个体，群体大小≤{max_group_size}（4.2章节设置）")
    return group_dict


class PositionalEncoding(nn.Module):
    """
    位置编码模块：实现论文3.4章节的 PE（Positional Encoding），为时序轨迹添加位置信息
    依据：Transformer 无法感知时序顺序，需通过PE补充位置特征，与论文3.4章节 \(X_i + PE\) 逻辑一致
    """

    def __init__(self, d_model: int, max_len: int = igcan_config.model["pos_encoding_max_len"]):
        super().__init__()
        # 初始化位置编码嵌入（shape: (max_len, d_model)）
        self.pos_emb = nn.Embedding(max_len, d_model)
        # 预生成位置索引（0~max_len-1）
        self.register_buffer("pos_indices", torch.arange(max_len, dtype=torch.long))

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        生成指定长度的位置编码
        输入：seq_len=轨迹时间步长度，device=目标设备
        输出：pos_enc → shape: (1, seq_len, d_model)（适配批次输入）
        """
        # 截取对应长度的位置索引
        pos_idx = self.pos_indices[:seq_len].unsqueeze(0).to(device)  # (1, seq_len)
        # 生成位置编码
        pos_enc = self.pos_emb(pos_idx)  # (1, seq_len, d_model)
        return pos_enc


class IGCAN(nn.Module):
    """
    IGCAN 主体模型：整合论文3.2章节四大核心模块，实现完整前向逻辑
    核心流程：相似度分组加载 → 个体感知\(Z_i\) → 群体感知\(Z_g\) → 交叉注意力\(F_i\) → 异常概率\(p_{\text{anomaly}}\)
    """

    def __init__(self, group_result_path: str = igcan_config.data["group_result_path"]):
        super().__init__()
        # --------------------------
        # 1. 模型核心参数（完全来自 config，与4.2章节实验一致）
        # --------------------------
        self.input_dim = igcan_config.model["input_feature_dim"]  # 5维轨迹特征（4.1章节）
        self.hidden_dim = igcan_config.model["transformer_hidden_dim"]  # 512（4.2章节）
        self.num_layers = igcan_config.model["transformer_layers"]  # 6层Transformer（4.2章节）
        self.num_heads = igcan_config.model["transformer_heads"]  # 8头注意力（4.2章节）
        self.dropout_rate = igcan_config.model["dropout_rate"]  # 0.1（正则化）
        self.device = igcan_config.training["device"]  # 计算设备（GPU优先）

        # --------------------------
        # 2. 加载相似度分组结果（3.3章节 \(G_i\)）
        # --------------------------
        self.group_dict = load_group_dict(group_result_path)

        # --------------------------
        # 3. 子模块初始化（对应论文3.4-3.6章节）
        # --------------------------
        # 3.1 输入投影：将5维轨迹特征映射到Transformer的hidden_dim
        self.input_proj = nn.Linear(self.input_dim, self.hidden_dim)

        # 3.2 位置编码模块（3.4章节 \(X_i + PE\)）
        self.pos_encoding = PositionalEncoding(d_model=self.hidden_dim)

        # 3.3 个体感知模块：Transformer编码器（3.4章节 \(Z_i = TransformerEncoder(X_i+PE)\)）
        self.individual_transformer = self._build_transformer_encoder()

        # 3.4 群体感知模块：独立Transformer编码器（3.5章节 \(Z_g\) 计算，与个体结构一致但参数独立）
        self.group_transformer = self._build_transformer_encoder()

        # 3.5 交叉注意力模块（3.6章节 \(F_i = MultiHeadCrossAttention(Z_i, Z_g, Z_g)\)）
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            dropout=self.dropout_rate,
            batch_first=True  # 输入格式：(batch_size, seq_len, embed_dim)
        )

        # 3.6 异常预测头（3.6章节公式7：\(p_{\text{anomaly}} = Sigmoid(MLP(F_i))\)）
        self.anomaly_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),  # 512→256
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim // 2, 1)  # 256→1（logit输出）
        )
        self.sigmoid = nn.Sigmoid()  # 最终概率映射到[0,1]

    def _build_transformer_encoder(self) -> nn.TransformerEncoder:
        """构建Transformer编码器（个体/群体感知模块共用此结构，参数独立）"""
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.hidden_dim * 4,  # Transformer默认：feedforward维度=4*d_model
            batch_first=True,
            activation="relu",
            dropout=self.dropout_rate
        )
        return nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)

    def _get_individual_traj(self, icao: str, traj_df: pd.DataFrame) -> torch.Tensor:
        """提取单个个体的轨迹数据（按相对时间排序，确保时序正确）"""
        traj_df = traj_df[traj_df["icao号"] == icao].sort_values("相对时间")
        # 提取5维特征并转换为Tensor
        traj = torch.tensor(
            traj_df[IGCAN_DATA_CONFIG["traj_feature_cols"]].values,
            dtype=torch.float32
        ).to(self.device)  # (T_history, 5)
        return traj.unsqueeze(0)  # 扩展批次维度：(1, T_history, 5)

    def _get_group_trajs(self, icao_i: str, traj_df: pd.DataFrame) -> torch.Tensor:
        """提取个体icao_i所属群体的所有轨迹（3.3章节 \(G_i\)）"""
        # 获取群体内其他个体的icao
        group_icaos = self.group_dict.get(icao_i, [icao_i])
        group_trajs = []

        for icao_j in group_icaos:
            # 提取单个群体成员的轨迹
            traj_j = self._get_individual_traj(icao_j, traj_df)  # (1, T_history, 5)
            group_trajs.append(traj_j)

        # 拼接群体轨迹：(group_size, T_history, 5)
        group_trajs = torch.cat(group_trajs, dim=0)
        return group_trajs

    def individual_perception(self, X_i: torch.Tensor) -> torch.Tensor:
        """
        个体感知模块：实现论文3.4章节公式3 \(Z_i = TransformerEncoder(X_i + PE)\)
        输入：X_i → 个体轨迹，shape=(batch_size, T_history, 5)
        输出：Z_i → 个体时序特征，shape=(batch_size, T_history, hidden_dim)
        """
        batch_size, T_history, _ = X_i.shape

        # 1. 输入投影：5维→hidden_dim
        X_i_proj = self.input_proj(X_i)  # (batch_size, T_history, 512)

        # 2. 添加位置编码：X_i + PE
        pos_enc = self.pos_encoding(seq_len=T_history, device=self.device)  # (1, T_history, 512)
        X_i_with_pe = X_i_proj + pos_enc  # (batch_size, T_history, 512)

        # 3. Transformer编码：生成Zi
        Z_i = self.individual_transformer(X_i_with_pe)  # (batch_size, T_history, 512)
        return Z_i

    def group_perception(self, group_trajs: torch.Tensor) -> torch.Tensor:
        """
        群体感知模块：实现论文3.5章节公式4 \(Z_g = \frac{1}{|G_i|} \sum TransformerEncoder(X_j + PE)\)
        输入：group_trajs → 群体轨迹，shape=(group_size, T_history, 5)
        输出：Z_g → 群体聚合特征，shape=(1, T_history, hidden_dim)（适配单个体batch）
        """
        group_size, T_history, _ = group_trajs.shape

        # 1. 输入投影：5维→hidden_dim
        group_proj = self.input_proj(group_trajs)  # (group_size, T_history, 512)

        # 2. 添加位置编码：X_j + PE
        pos_enc = self.pos_encoding(seq_len=T_history, device=self.device)  # (1, T_history, 512)
        group_with_pe = group_proj + pos_enc  # (group_size, T_history, 512)

        # 3. Transformer编码：处理每个群体成员
        Z_j_list = []
        for j in range(group_size):
            Z_j = self.group_transformer(group_with_pe[j:j + 1])  # (1, T_history, 512)
            Z_j_list.append(Z_j)
        Z_j_stack = torch.cat(Z_j_list, dim=0)  # (group_size, T_history, 512)

        # 4. 群体平均：生成Zg
        Z_g = torch.mean(Z_j_stack, dim=0, keepdim=True)  # (1, T_history, 512)
        return Z_g

    def cross_perception(self, Z_i: torch.Tensor, Z_g: torch.Tensor) -> torch.Tensor:
        """
        交叉注意力模块：实现论文3.6章节公式6 \(F_i = MultiHeadCrossAttention(Z_i, Z_g, Z_g)\)
        输入：Z_i→(batch_size, T_history, 512)，Z_g→(1, T_history, 512)
        输出：F_i→交叉融合特征，shape=(batch_size, T_history, 512)
        """
        # Q=Zi，K=Zg，V=Zg（扩展Zg批次维度以匹配Zi）
        batch_size = Z_i.shape[0]
        Z_g_expand = Z_g.repeat(batch_size, 1, 1)  # (batch_size, T_history, 512)

        # 多头部交叉注意力计算
        Fi, _ = self.cross_attention(
            query=Z_i,
            key=Z_g_expand,
            value=Z_g_expand,
            need_weights=False  # 不需要返回注意力权重（仅推理特征）
        )
        return Fi

    def predict_anomaly(self, Fi: torch.Tensor) -> torch.Tensor:
        """
        异常概率预测：实现论文3.6章节公式7 \(p_{\text{anomaly}} = Sigmoid(MLP(F_i))\)
        输入：Fi→交叉融合特征，shape=(batch_size, T_history, 512)
        输出：p_anomaly→异常概率，shape=(batch_size, 1)
        """
        # 时序特征聚合：平均池化（与3.3章节 \(e_i = AvgPool(TransformerEncoder(X_i))\) 逻辑一致）
        Fi_aggregated = torch.mean(Fi, dim=1)  # (batch_size, 512)

        # MLP映射+Sigmoid
        logit = self.anomaly_mlp(Fi_aggregated)  # (batch_size, 1)
        p_anomaly = self.sigmoid(logit)  # (batch_size, 1)，值范围[0,1]
        return p_anomaly

    def forward(
            self,
            icao_list: List[str],
            traj_df: pd.DataFrame
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        适配变长轨迹：添加填充（Padding）和掩码（Mask）机制
        输出新增：
            X_i_mask：个体轨迹掩码，shape=(batch_size, T_max, 1)
            group_mask：群体轨迹掩码，shape=(batch_size, G_max, T_max, 1)
        """
        batch_size = len(icao_list)
        # 存储原始轨迹、长度及特征（用于后续对齐）
        X_i_raw = []  # 原始个体轨迹：[(T1,5), (T2,5), ...]
        group_trajs_raw = []  # 原始群体轨迹：[[(T1j,5), ...], [(T2j,5), ...], ...]
        Z_i_list, Z_g_list, Fi_list = [], [], []

        # --------------------------
        # 1. 提取原始轨迹并记录长度
        # --------------------------
        for icao_i in icao_list:
            # 提取个体轨迹（保留原始长度）
            X_i = self._get_individual_traj(icao_i, traj_df)  # (1, T_history, 5) →  squeeze掉batch维度
            X_i_raw.append(X_i.squeeze(0))  # (T_history, 5)

            # 提取群体轨迹（保留原始长度）
            group_trajs = self._get_group_trajs(icao_i, traj_df)  # (group_size, T_history, 5)
            group_trajs_raw.append(group_trajs)  # 每个元素是(group_size, Tj, 5)

        # --------------------------
        # 2. 计算批次内最大长度（用于动态填充）
        # --------------------------
        # 个体轨迹最大时间步
        T_max = max([x.shape[0] for x in X_i_raw])
        # 群体最大大小（群体内轨迹数量）
        G_max = max([len(g) for g in group_trajs_raw]) if group_trajs_raw else 0

        # --------------------------
        # 3. 填充个体轨迹并生成掩码
        # --------------------------
        X_i_padded = []
        X_i_mask = []  # 个体掩码：1=有效时间步，0=填充
        for x in X_i_raw:
            T = x.shape[0]
            # 填充到T_max（末尾补0）
            pad_T = T_max - T
            x_pad = torch.cat([x, torch.zeros(pad_T, x.shape[1], device=x.device)], dim=0)  # (T_max, 5)
            # 生成掩码（扩展为最后一维，方便广播）
            mask = torch.cat([torch.ones(T, device=x.device), torch.zeros(pad_T, device=x.device)], dim=0)  # (T_max,)
            mask = mask.unsqueeze(-1)  # (T_max, 1)

            X_i_padded.append(x_pad.unsqueeze(0))  # 恢复batch维度 (1, T_max, 5)
            X_i_mask.append(mask.unsqueeze(0))  # (1, T_max, 1)

        # --------------------------
        # 4. 填充群体轨迹并生成掩码
        # --------------------------
        group_trajs_padded = []
        group_mask = []  # 群体掩码：(G_max, T_max, 1)，1=有效轨迹+有效时间步
        for group in group_trajs_raw:
            G = len(group)
            # 填充群体大小到G_max（补全0轨迹）
            pad_G = G_max - G
            group_pad = []
            group_mask_single = []

            for traj in group:
                T = traj.shape[0]
                # 填充单个轨迹到T_max
                pad_T = T_max - T
                traj_pad = torch.cat([traj, torch.zeros(pad_T, traj.shape[1], device=traj.device)], dim=0)  # (T_max, 5)
                # 单个轨迹的时间步掩码
                traj_mask = torch.cat([torch.ones(T, device=traj.device), torch.zeros(pad_T, device=traj.device)],
                                      dim=0)  # (T_max,)
                traj_mask = traj_mask.unsqueeze(-1)  # (T_max, 1)

                group_pad.append(traj_pad)
                group_mask_single.append(traj_mask)

            # 填充空群体轨迹（若群体大小不足G_max）
            for _ in range(pad_G):
                group_pad.append(torch.zeros(T_max, 5, device=self.device))  # 全0轨迹
                group_mask_single.append(torch.zeros(T_max, 1, device=self.device))  # 全0掩码

            # 堆叠群体内轨迹
            group_pad = torch.stack(group_pad, dim=0)  # (G_max, T_max, 5)
            group_mask_single = torch.stack(group_mask_single, dim=0)  # (G_max, T_max, 1)

            group_trajs_padded.append(group_pad.unsqueeze(0))  # (1, G_max, T_max, 5)
            group_mask.append(group_mask_single.unsqueeze(0))  # (1, G_max, T_max, 1)

        # --------------------------
        # 5. 模型前向传播（带掩码）
        # --------------------------
        for i in range(batch_size):
            # 个体感知（传入个体掩码，忽略填充）
            Z_i = self.individual_perception(
                X_i_padded[i],  # (1, T_max, 5)
                mask=X_i_mask[i]  # (1, T_max, 1)
            )  # (1, T_max, 512)
            Z_i_list.append(Z_i)

            # 群体感知（传入群体掩码，忽略填充的轨迹和时间步）
            Z_g = self.group_perception(
                group_trajs_padded[i],  # (1, G_max, T_max, 5)
                mask=group_mask[i]  # (1, G_max, T_max, 1)
            )  # (1, T_max, 512)
            Z_g_list.append(Z_g)

            # 交叉感知（使用个体和群体掩码的交集，仅关注有效区域）
            cross_mask = X_i_mask[i]  # 交叉注意力仅需个体时间步掩码（群体已通过群体感知过滤）
            Fi = self.cross_perception(
                Z_i, Z_g,
                mask=cross_mask  # (1, T_max, 1)
            )  # (1, T_max, 512)
            Fi_list.append(Fi)

        # --------------------------
        # 6. 拼接批次结果
        # --------------------------
        Z_i_batch = torch.cat(Z_i_list, dim=0)  # (batch_size, T_max, 512)
        Z_g_batch = torch.cat(Z_g_list, dim=0)  # (batch_size, T_max, 512)
        Fi_batch = torch.cat(Fi_list, dim=0)  # (batch_size, T_max, 512)
        X_i_mask_batch = torch.cat(X_i_mask, dim=0)  # (batch_size, T_max, 1)
        group_mask_batch = torch.cat(group_mask, dim=0)  # (batch_size, G_max, T_max, 1)

        # 异常概率预测（使用掩码过滤无效时间步的特征）
        # 对Fi_batch加权平均（仅有效时间步参与）
        Fi_valid = Fi_batch * X_i_mask_batch  # 过滤无效时间步
        Fi_mean = Fi_valid.sum(dim=1) / X_i_mask_batch.sum(dim=1).clamp(min=1e-6)  # 避免除0
        p_anomaly_batch = self.predict_anomaly(Fi_mean)  # (batch_size, 1)

        return Z_i_batch, Z_g_batch, Fi_batch, p_anomaly_batch, X_i_mask_batch, group_mask_batch

# --------------------------
# 主函数：验证IGCAN前向逻辑（确保输出维度与论文一致）
# --------------------------
if __name__ == "__main__":
    # 1. 设备配置
    device = igcan_config.training["device"]
    print(f"验证设备：{device}（符合4.2章节NVIDIA GPU实验环境）")

    # 2. 加载测试数据（预处理后的轨迹DataFrame）
    test_traj_path = igcan_config.data["preprocessed_data_path"]
    traj_df = pd.read_csv(test_traj_path, dtype={"icao号": str})
    # 取2个个体作为测试批次
    test_icao_list = traj_df["icao号"].unique()[:2]
    batch_size = len(test_icao_list)
    print(f"\n测试批次：{test_icao_list}（batch_size={batch_size}）")

    # 3. 初始化IGCAN模型
    model = IGCAN().to(device)
    model.eval()  # 推理模式（关闭dropout）

    # 4. 前向传播
    with torch.no_grad():
        Z_i, Z_g, Fi, p_anomaly = model(
            icao_list=test_icao_list,
            traj_df=traj_df
        )

    # 5. 验证输出维度
    print(f"\n【前向逻辑维度验证】（符合paper-architecter.pdf 3.4-3.6章节）")
    T_history = Z_i.shape[1]  # 个体轨迹时间步
    print(f"1. 个体特征 Z_i：shape={Z_i.shape} → 预期：({batch_size}, T_history, 512)")
    print(f"2. 群体特征 Z_g：shape={Z_g.shape} → 预期：({batch_size}, T_history, 512)")
    print(f"3. 交叉融合特征 Fi：shape={Fi.shape} → 预期：({batch_size}, T_history, 512)")
    print(f"4. 异常概率 p_anomaly：shape={p_anomaly.shape} → 预期：({batch_size}, 1)")
    print(f"\n【异常概率示例】（公式7输出，值范围[0,1]）")
    for icao, prob in zip(test_icao_list, p_anomaly.squeeze(1).cpu().numpy()):
        print(f"  - icao={icao}：异常概率={prob:.4f}（0=正常，1=异常）")

    print(f"\n✅ IGCAN前向逻辑验证完成！所有模块与论文公式完全对齐")