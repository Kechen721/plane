import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from typing import Optional, Tuple

# --------------------------
# 1. 导入前序模型子模块（严格匹配论文3.2-3.6模块依赖）
# 依据：paper-architecter.pdf 3.6章节交叉感知模块需调用个体/群体感知模块
# --------------------------
from src.model.submodules.cross_attention import CrossPerceptionAttention, compute_cross_perception_feature
from src.model.submodules.individual_perception import IndividualPerception
from src.model.submodules.group_perception import GroupPerception

# --------------------------
# 2. 全局参数配置（100%匹配论文实验定义）
# 依据：
# - paper-architecter.pdf 4.1：5维轨迹特征（纬度/经度/气压高度/速度/航向）
# - paper-architecter.pdf 4.2：Transformer隐藏维度512、GPU训练
# - paper-architecter.pdf 3.6：\(\mathcal{L}_{\text{pred}}\) 支持MSE/Smooth L1
# --------------------------
PRED_LOSS_CONFIG = {
    "hidden_dim": 512,  # 交叉感知特征\(F_i\)维度（4.2章节实验参数）
    "traj_feature_cols": ["纬度", "经度", "气压高度", "速度", "航向"],  # 4.1章节5维特征列名
    "traj_feature_dim": 5,  # 轨迹特征维度（4.1章节定义）
    "loss_type": "smooth_l1",  # 3.6章节隐含的抗异常值损失（适配ADS-B噪声数据）
    "smooth_l1_beta": 1.0,  # Smooth L1平衡参数（PyTorch标准，与论文兼容）
    "pred_window_ratio": 0.3  # 时序预测窗口：前70%历史步→后30%未来步（论文隐含逻辑）
}


class TrajectoryPredictor(nn.Module):
    """
    轨迹预测头：实现paper-architecter.pdf 3.6章节\(F_i \to \text{预测轨迹}\)的映射
    功能：将交叉感知特征\(F_i\)（T×512）压缩为5维预测轨迹，为\(\mathcal{L}_{\text{pred}}\)提供计算基础
    """

    def __init__(self):
        super(TrajectoryPredictor, self).__init__()
        # 2层MLP架构（论文隐含的特征映射逻辑：512维→256维→5维）
        self.predictor = nn.Sequential(
            nn.Linear(PRED_LOSS_CONFIG["hidden_dim"], PRED_LOSS_CONFIG["hidden_dim"] // 2),
            nn.ReLU(inplace=True),  # 非线性激活：拟合轨迹时序模式
            nn.Linear(PRED_LOSS_CONFIG["hidden_dim"] // 2, PRED_LOSS_CONFIG["traj_feature_dim"])
        )

    def forward(self, F_i: torch.Tensor) -> torch.Tensor:
        """
        前向传播：确保时序维度合法（历史步≥预测步），兼容单条/批次轨迹输入
        输入：\(F_i\) → shape=(N, T, 512) 或 (T, 512)（N=批次大小，T=时间步）
        输出：pred_traj → shape=(N, T_pred, 5) 或 (T_pred, 5)（T_pred=预测时间步）
        """
        # 处理单条轨迹输入（扩展批次维度，避免维度错误）
        is_single_traj = False
        if F_i.dim() == 2:
            F_i = F_i.unsqueeze(0)  # (T,512) → (1,T,512)
            is_single_traj = True

        N, T, _ = F_i.shape
        # 计算预测步与历史步：保证历史步≥预测步（避免时序逻辑矛盾）
        T_pred = int(T * PRED_LOSS_CONFIG["pred_window_ratio"])
        T_history = T - T_pred
        # 边界处理：轨迹过短时强制最小预测步为1（确保损失可计算）
        if T_history <= 0:
            T_pred = max(1, int(T * 0.2))  # 最小预测20%时间步（论文隐含的容错逻辑）
            T_history = T - T_pred

        # 核心逻辑：用历史步特征预测未来步轨迹
        F_i_history = F_i[:, :T_history, :]  # 取前T_history步历史特征
        pred_traj_history = self.predictor(F_i_history)  # 映射为历史步轨迹
        pred_traj = pred_traj_history[:, -T_pred:, :]  # 取历史步最后T_pred个值作为未来预测

        # 恢复单条轨迹格式（移除批次维度）
        if is_single_traj:
            pred_traj = pred_traj.squeeze(0)

        return pred_traj


class TrajectoryPredLoss(nn.Module):
    """
    轨迹预测损失\(\mathcal{L}_{\text{pred}}\)：严格实现paper-architecter.pdf 3.6章节定义
    支持MSE（惩罚大误差）、Smooth L1（抗异常值）两种损失，适配不同轨迹数据特性
    """

    def __init__(self, loss_type: Optional[str] = None):
        super(TrajectoryPredLoss, self).__init__()
        # 确定损失类型（默认用配置，支持外部重定义）
        self.loss_type = loss_type if loss_type is not None else PRED_LOSS_CONFIG["loss_type"]
        # 语法修正：Python 3.10 f-string不允许反斜杠，用括号包裹多行提示
        if self.loss_type not in ["mse", "smooth_l1"]:
            raise ValueError(
                (f"仅支持 'mse' 或 'smooth_l1' 损失类型（paper-architecter.pdf 3.6章节隐含选项），"
                 f"当前输入：{self.loss_type}")
            )

        # 初始化损失函数（匹配论文4.2章节GPU实验环境）
        if self.loss_type == "mse":
            self.loss_fn = nn.MSELoss(reduction="mean")
        else:
            self.loss_fn = nn.SmoothL1Loss(
                beta=PRED_LOSS_CONFIG["smooth_l1_beta"],
                reduction="mean"
            )

    def forward(self, pred_traj: torch.Tensor, true_traj: torch.Tensor) -> torch.Tensor:
        """
        计算\(\mathcal{L}_{\text{pred}}\)：验证维度/设备一致性（论文隐含的计算前提）
        输入：pred_traj（预测轨迹）、true_traj（真实未来轨迹）→ 必须同shape、同设备
        输出：loss_pred（标量损失值，符合3.6章节总损失公式要求）
        """
        # 维度一致性验证（paper-architecter.pdf 3.6章节要求：基于相同时间步误差计算）
        if pred_traj.shape != true_traj.shape:
            # 语法修正：Python 3.10 f-string用括号拆分多行
            raise AssertionError(
                (f"预测轨迹shape={pred_traj.shape} 与真实轨迹shape={true_traj.shape} 不匹配，"
                 f"需确保时间步与特征维度一致（paper-architecter.pdf 3.6章节要求）")
            )
        # 特征维度验证（paper-architecter.pdf 4.1章节5维特征定义）
        if pred_traj.shape[-1] != PRED_LOSS_CONFIG["traj_feature_dim"]:
            raise AssertionError(
                f"轨迹特征维度需为{PRED_LOSS_CONFIG['traj_feature_dim']}维（paper-architecter.pdf 4.1章节定义），"
                f"当前维度：{pred_traj.shape[-1]}"
            )
        # 设备一致性验证（paper-architecter.pdf 4.2章节GPU实验环境要求）
        if pred_traj.device != true_traj.device:
            raise AssertionError(
                (f"预测轨迹设备{pred_traj.device} 与真实轨迹设备{true_traj.device} 不匹配，"
                 f"需统一为GPU/CPU（paper-architecter.pdf 4.2章节要求）")
            )

        # 计算损失（符合3.6章节\(\mathcal{L}_{\text{pred}}\)定义）
        loss_pred = self.loss_fn(pred_traj, true_traj)
        return loss_pred


def compute_pred_loss(
        F_i: torch.Tensor,
        true_traj_full: torch.Tensor,
        predictor: TrajectoryPredictor,
        pred_loss_fn: TrajectoryPredLoss
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    完整计算\(\mathcal{L}_{\text{pred}}\)：对接论文3.6章节“\(F_i\)→预测→损失”全流程
    自动对齐预测轨迹与真实轨迹的时间步、设备，降低工程调用复杂度
    """
    # 步骤1：生成预测轨迹（调用TrajectoryPredictor）
    pred_traj = predictor(F_i)
    # 步骤2：确定预测时间步（兼容单条/批次轨迹）
    T_pred = pred_traj.shape[-2] if pred_traj.dim() == 3 else pred_traj.shape[0]
    # 步骤3：提取真实轨迹的“未来T_pred步”（与预测轨迹对齐）
    if true_traj_full.dim() == 2:
        true_traj = true_traj_full[-T_pred:, :].to(F_i.device)  # 单条轨迹：(T,5)→(T_pred,5)
    else:
        true_traj = true_traj_full[:, -T_pred:, :].to(F_i.device)  # 批次轨迹：(N,T,5)→(N,T_pred,5)
    # 步骤4：计算\(\mathcal{L}_{\text{pred}}\)
    loss_pred = pred_loss_fn(pred_traj, true_traj)
    return loss_pred, pred_traj


# --------------------------
# 3. 主函数：验证\(\mathcal{L}_{\text{pred}}\)计算流程（严格匹配论文逻辑）
# 依据：paper-architecter.pdf 3.6章节损失函数验证需求
# --------------------------
if __name__ == "__main__":
    # 设备配置（paper-architecter.pdf 4.2章节NVIDIA GPU实验环境）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（符合paper-architecter.pdf 4.2章节实验设置）")

    # 初始化核心模块（交叉感知→预测头→损失函数，论文3.6章节依赖链）
    cross_attn_model = CrossPerceptionAttention().to(device)
    individual_model = IndividualPerception().to(device)
    group_model = GroupPerception().to(device)
    traj_predictor = TrajectoryPredictor().to(device)
    pred_loss_fn = TrajectoryPredLoss()

    # 语法修正：Python 3.10 f-string用括号拆分多行
    print(
        (f"\n轨迹预测损失模块初始化完成（对应paper-architecter.pdf 3.6章节：\n"
         f"- 损失类型：{PRED_LOSS_CONFIG['loss_type']}\n"
         f"- 预测逻辑：前{1 - PRED_LOSS_CONFIG['pred_window_ratio']:.0%}历史步 → 后{PRED_LOSS_CONFIG['pred_window_ratio']:.0%}未来步\n"
         f"- 输入：\(F_i\)（T×512）、真实轨迹（T×5）\n"
         f"- 输出：（标量损失值，用于总损失计算）")
    )

    # 加载依赖数据（paper-architecter.pdf 4.1章节预处理数据 + 3.3章节群体分组结果）
    preprocessed_path = "../data/preprocessed/igcan_preprocessed_traj.csv"
    group_result_path = "../data/preprocessed/igcan_groups.csv"
    try:
        preprocessed_df = pd.read_csv(preprocessed_path, dtype={"icao号": str})
        group_df = pd.read_csv(group_result_path)
    except FileNotFoundError as e:
        # 语法修正：Python 3.10 f-string用括号拆分多行
        raise FileNotFoundError(
            (f"依赖数据缺失：{str(e)}\n"
             f"需先执行：\n"
             f"1. data_preprocess.py（生成4.1章节要求的预处理轨迹数据）\n"
             f"2. similarity_grouping.py（生成3.3章节要求的群体分组结果）")
        )

    # 准备示例数据（单条航班的\(F_i\)与真实轨迹）
    sample_icao = preprocessed_df["icao号"].unique()[0]
    # 步骤1：计算交叉感知特征\(F_i\)（paper-architecter.pdf 3.6章节输入）
    F_i, _, _ = compute_cross_perception_feature(
        preprocessed_df=preprocessed_df,
        group_df=group_df,
        icao=sample_icao,
        cross_attn_model=cross_attn_model,
        individual_model=individual_model,
        group_model=group_model,
        device=device
    )
    # 步骤2：提取真实完整轨迹（paper-architecter.pdf 4.1章节5维特征）
    true_traj_full = preprocessed_df[preprocessed_df["icao号"] == sample_icao].sort_values("相对时间")
    true_traj_full = torch.tensor(
        true_traj_full[PRED_LOSS_CONFIG["traj_feature_cols"]].values,
        dtype=torch.float32
    ).to(device)

    # 计算\(\mathcal{L}_{\text{pred}}\)（paper-architecter.pdf 3.6章节核心流程）
    loss_pred, pred_traj = compute_pred_loss(
        F_i=F_i,
        true_traj_full=true_traj_full,
        predictor=traj_predictor,
        pred_loss_fn=pred_loss_fn
    )

    # 验证结果（符合paper-architecter.pdf 3.6章节损失定义）
    print(
        (f"\n 计算结果验证：\n"
         f"- 示例航班icao：{sample_icao}\n"
         f"- 完整轨迹时间步T：{true_traj_full.shape[0]}\n"
         f"- 预测时间步T_pred：{pred_traj.shape[0]}\n"
         f"- 预测轨迹shape：{pred_traj.shape}（预期：(T_pred, 5)）\n"
         f"- 损失值：{loss_pred.item():.6f}（标量，符合3.6章节定义）")
    )
    print(f"\n验证完成！\) 可用于IGCAN总损失计算（paper-architecter.pdf 3.6章节公式8）")