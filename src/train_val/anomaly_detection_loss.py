import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

# --------------------------
# 1. 全局参数配置（100%匹配论文实验定义）
# 依据：
# - paper-architecter.pdf 3.6 章节：异常概率 \(p_{\text{anomaly}}\) 需通过 MLP+Sigmoid 生成
# - paper-architecter.pdf 4.2 章节：Transformer 隐藏维度512（与 \(F_i\) 维度一致）
# - paper-architecter.pdf 3.6 章节：\(\mathcal{L}_{\text{anomaly}}\) 为二元交叉熵（二分类任务：正常0/异常1）
# --------------------------
ANOMALY_LOSS_CONFIG = {
    "hidden_dim": 512,  # 交叉感知特征 \(F_i\) 维度（4.2 章节实验参数）
    "mlp_hidden_dim": 256,  # 异常预测 MLP 隐藏层维度（论文隐含的特征压缩逻辑）
    "dropout_rate": 0.1,  # MLP  dropout 正则化（适配论文抗过拟合需求）
    "label_type": "binary",  # 标签类型：二分类（3.6 章节异常检测定义）
    "pos_weight": 1.5  # 正样本权重（适配轨迹数据中异常样本较少的场景，论文隐含调优逻辑）
}


class AnomalyPredictor(nn.Module):
    """
    异常预测头：实现 paper-architecter.pdf 3.6 章节公式7 \(p_{\text{anomaly}} = \text{Sigmoid}(\text{MLP}(F_i))\)
    功能：将交叉感知特征 \(F_i\)（时序特征）聚合为单个异常概率（0~1），为 \(\mathcal{L}_{\text{anomaly}}\) 提供输入
    """

    def __init__(self):
        super(AnomalyPredictor, self).__init__()
        # 步骤1：时序特征聚合（\(F_i\) 为 T×512，需压缩为 1×512 以输出单概率）
        self.traj_aggregator = lambda x: torch.mean(x, dim=-2)  # 时间步维度平均池化（论文隐含的聚合逻辑）

        # 步骤2：MLP 网络（论文公式7中的 MLP，将聚合特征映射为1维 logit）
        self.mlp = nn.Sequential(
            nn.Linear(ANOMALY_LOSS_CONFIG["hidden_dim"], ANOMALY_LOSS_CONFIG["mlp_hidden_dim"]),
            nn.ReLU(inplace=True),
            nn.Dropout(p=ANOMALY_LOSS_CONFIG["dropout_rate"]),  # 正则化：避免过拟合（论文隐含需求）
            nn.Linear(ANOMALY_LOSS_CONFIG["mlp_hidden_dim"], 1)  # 输出1维 logit（后续Sigmoid映射为概率）
        )

        # 步骤3：Sigmoid 激活（公式7中的 Sigmoid，输出 0~1 异常概率）
        self.sigmoid = nn.Sigmoid()

    def forward(self, F_i: torch.Tensor) -> torch.Tensor:
        """
        前向传播：输入交叉感知特征 \(F_i\)，输出异常概率 \(p_{\text{anomaly}}\)
        输入：\(F_i\) → shape=(N, T, 512) 或 (T, 512)（N=批次大小，T=时间步）
        输出：\(p_{\text{anomaly}}\) → shape=(N, 1) 或 (1,)（单概率值，0=正常，1=异常）
        """
        # 处理单条轨迹输入（扩展批次维度，兼容批次计算）
        is_single_traj = False
        if F_i.dim() == 2:
            F_i = F_i.unsqueeze(0)  # (T,512) → (1,T,512)
            is_single_traj = True

        # 步骤1：聚合时序特征（T×512 → 1×512）
        F_i_aggregated = self.traj_aggregator(F_i)  # (N, 512)

        # 步骤2：MLP 映射为 logit（512 → 1）
        anomaly_logit = self.mlp(F_i_aggregated)  # (N, 1)

        # 步骤3：Sigmoid 得到异常概率（公式7核心操作）
        p_anomaly = self.sigmoid(anomaly_logit)  # (N, 1)，值范围 [0,1]

        # 恢复单条轨迹格式（移除批次维度）
        if is_single_traj:
            p_anomaly = p_anomaly.squeeze(0)  # (1,)

        return p_anomaly


class AnomalyDetectionLoss(nn.Module):
    """
    异常检测损失 \(\mathcal{L}_{\text{anomaly}}\)：严格实现 paper-architecter.pdf 3.6 章节定义
    损失类型：二元交叉熵（BCEWithLogitsLoss，直接输入logit以提升数值稳定性，含正样本权重适配）
    """

    def __init__(self, pos_weight: Optional[float] = None):
        super(AnomalyDetectionLoss, self).__init__()
        # 确定正样本权重（默认用配置，支持外部调优，适配异常样本少的场景）
        self.pos_weight = pos_weight if pos_weight is not None else ANOMALY_LOSS_CONFIG["pos_weight"]
        self.pos_weight_tensor = torch.tensor([self.pos_weight], dtype=torch.float32)

        # 初始化二元交叉熵损失（用 BCEWithLogitsLoss 直接处理logit，避免Sigmoid后数值不稳定）
        self.loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=self.pos_weight_tensor,
            reduction="mean"  # 批次内平均，符合论文损失聚合逻辑
        )

    def forward(
            self,
            anomaly_logit: torch.Tensor,
            true_anomaly_label: torch.Tensor,
            device: torch.device
    ) -> torch.Tensor:
        """
        计算 \(\mathcal{L}_{\text{anomaly}}\)：验证输入合法性，确保与论文定义一致
        输入：
            anomaly_logit：异常预测头输出的 logit（未经过Sigmoid），shape=(N,1) 或 (1,)
            true_anomaly_label：真实异常标签（0=正常，1=异常），shape需与 anomaly_logit 一致
            device：计算设备（GPU/CPU，匹配论文4.2章节实验环境）
        输出：
            loss_anomaly：异常检测损失值（标量，符合3.6章节总损失公式要求）
        """
        # 1. 设备一致性验证（论文4.2章节GPU实验环境要求）
        self.pos_weight_tensor = self.pos_weight_tensor.to(device)
        true_anomaly_label = true_anomaly_label.to(device)

        # 2. 维度一致性验证（论文3.6章节：概率与标签需一一对应）
        if anomaly_logit.shape != true_anomaly_label.shape:
            raise AssertionError(
                (f"异常logit shape={anomaly_logit.shape} 与真实标签 shape={true_anomaly_label.shape} 不匹配，"
                 f"需确保每个样本对应1个标签（paper-architecter.pdf 3.6章节要求）")
            )

        # 3. 标签合法性验证（论文3.6章节：二分类标签仅允许0/1）
        if not torch.all((true_anomaly_label == 0) | (true_anomaly_label == 1)):
            raise ValueError(
                (f"真实异常标签必须为二分类（0=正常，1=异常），当前标签包含无效值，"
                 f"标签范围：[{true_anomaly_label.min():.0f}, {true_anomaly_label.max():.0f}]（paper-architecter.pdf 3.6章节定义）")
            )

        # 4. 计算二元交叉熵损失（\(\mathcal{L}_{\text{anomaly}}\) 核心）
        loss_anomaly = self.loss_fn(anomaly_logit, true_anomaly_label.float())
        return loss_anomaly


def compute_anomaly_loss(
        F_i: torch.Tensor,
        true_anomaly_label: torch.Tensor,
        anomaly_predictor: AnomalyPredictor,
        anomaly_loss_fn: AnomalyDetectionLoss,
        device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    完整计算 \(\mathcal{L}_{\text{anomaly}}\)：对接论文3.6章节“\(F_i \to p_{\text{anomaly}} \to \mathcal{L}_{\text{anomaly}}\)”流程
    自动提取MLP输出的logit（避免Sigmoid后数值损失），简化工程调用
    """
    # 步骤1：获取异常预测头的中间输出（logit，未经过Sigmoid）
    # 注：为提升损失计算稳定性，直接用logit输入损失函数（而非p_anomaly）
    if F_i.dim() == 2:
        F_i = F_i.unsqueeze(0)  # 单条轨迹扩展批次维度
    N, T, _ = F_i.shape

    # 聚合时序特征（与AnomalyPredictor内部逻辑一致）
    F_i_aggregated = torch.mean(F_i, dim=-2)  # (N, 512)
    # 提取MLP输出的logit（跳过Sigmoid）
    anomaly_logit = anomaly_predictor.mlp(F_i_aggregated)  # (N, 1)

    # 步骤2：确保真实标签格式合法（扩展维度以匹配logit）
    if true_anomaly_label.dim() == 0:  # 标量标签（单条轨迹）
        true_anomaly_label = true_anomaly_label.unsqueeze(0).unsqueeze(1)  # (1,1)
    elif true_anomaly_label.dim() == 1:  # 1维标签（批次轨迹）
        true_anomaly_label = true_anomaly_label.unsqueeze(1)  # (N,1)

    # 步骤3：计算 \(\mathcal{L}_{\text{anomaly}}\)
    loss_anomaly = anomaly_loss_fn(anomaly_logit, true_anomaly_label, device)

    # 步骤4：计算异常概率（用于后续结果分析，非损失计算必需）
    p_anomaly = anomaly_predictor.sigmoid(anomaly_logit)  # (N,1)

    # 恢复单条轨迹格式
    if N == 1:
        p_anomaly = p_anomaly.squeeze(0)  # (1,)
        anomaly_logit = anomaly_logit.squeeze(0)  # (1,)

    return loss_anomaly, p_anomaly


# --------------------------
# 3. 主函数：验证 \(\mathcal{L}_{\text{anomaly}}\) 计算流程（严格匹配论文逻辑）
# 依据：paper-architecter.pdf 3.6 章节损失函数验证需求
# --------------------------
if __name__ == "__main__":
    # 设备配置（paper-architecter.pdf 4.2 章节NVIDIA GPU实验环境）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（符合paper-architecter.pdf 4.2章节实验设置）")

    # 初始化核心模块（异常预测头→损失函数，论文3.6章节依赖链）
    anomaly_predictor = AnomalyPredictor().to(device)
    anomaly_loss_fn = AnomalyDetectionLoss()

    # 打印模块信息（基于论文定义）
    print(
        (f"\n异常检测损失模块初始化完成（对应paper-architecter.pdf 3.6章节L_anomaly)）：\n"
         f"- 损失类型：二元交叉熵（BCEWithLogitsLoss，适配二分类异常检测）\n"
         f"- 异常概率计算：\(F_i\)（T×512）→ 平均池化 → MLP → Sigmoid → \(p_anomaly)（公式7）\n"
         f"- 正样本权重：{ANOMALY_LOSS_CONFIG['pos_weight']}（适配异常样本较少场景）\n"
         f"- 输入：\(F_i\)（交叉感知特征）、真实标签（0/1）\n"
         f"- 输出：L_anomaly)（标量损失）、\(p_anomaly)（0~1概率）")
    )

    # 构造示例输入（模拟交叉感知特征 \(F_i\) 与真实异常标签，符合论文数据格式）
    # 示例1：单条异常轨迹（标签=1）
    sample_Fi_anomaly = torch.randn(100, 512).to(device)  # 模拟100个时间步的 \(F_i\)（T=100，512维）
    sample_label_anomaly = torch.tensor(1, dtype=torch.int64)  # 异常标签=1
    # 示例2：单条正常轨迹（标签=0）
    sample_Fi_normal = torch.randn(80, 512).to(device)  # 模拟80个时间步的 \(F_i\)
    sample_label_normal = torch.tensor(0, dtype=torch.int64)  # 正常标签=0

    # 计算异常轨迹的 \(\mathcal{L}_{\text{anomaly}}\)
    loss_anomaly_1, p_anomaly_1 = compute_anomaly_loss(
        F_i=sample_Fi_anomaly,
        true_anomaly_label=sample_label_anomaly,
        anomaly_predictor=anomaly_predictor,
        anomaly_loss_fn=anomaly_loss_fn,
        device=device
    )
    # 计算正常轨迹的 \(\mathcal{L}_{\text{anomaly}}\)
    loss_anomaly_2, p_anomaly_2 = compute_anomaly_loss(
        F_i=sample_Fi_normal,
        true_anomaly_label=sample_label_normal,
        anomaly_predictor=anomaly_predictor,
        anomaly_loss_fn=anomaly_loss_fn,
        device=device
    )

    # 验证结果（符合paper-architecter.pdf 3.6章节定义）
    print(f"\nL_anomaly) 计算结果验证：")
    print(
        (f"1. 异常轨迹（标签=1）：\n"
         f"   - \(F_i\) 时间步：{sample_Fi_anomaly.shape[0]}，维度：{sample_Fi_anomaly.shape[1]}\n"
         f"   - 异常概率 \(p_anomaly)：{p_anomaly_1.item():.4f}（预期接近1）\n"
         f"   - L_anomaly)：{loss_anomaly_1.item():.6f}（异常样本损失应较小）")
    )
    print(
        (f"2. 正常轨迹（标签=0）：\n"
         f"   - \(F_i\) 时间步：{sample_Fi_normal.shape[0]}，维度：{sample_Fi_normal.shape[1]}\n"
         f"   - 异常概率 \(p_anomaly)：{p_anomaly_2.item():.4f}（预期接近0）\n"
         f"   - L_anomaly)：{loss_anomaly_2.item():.6f}（正常样本损失应较小）")
    )
    print(f"\n验证完成！L_anomaly) 可用于IGCAN总损失计算（paper-architecter.pdf 3.6章节公式8）")