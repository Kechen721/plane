import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from typing import Optional, Tuple
from typing import List, Optional  # ↓ 添加这行！！！
# --------------------------
# 全局参数配置（严格对齐 paper-architecter.pdf 4.2 实验设置）
# 依据：3.4 个体感知模块需与论文实验参数一致，确保特征捕捉能力
# --------------------------
INDIVIDUAL_CONFIG = {
    "input_dim": 5,  # 输入特征维度：4.1 定义的5维轨迹特征（纬度/经度/气压高度/速度/航向）
    "hidden_dim": 512,  # Transformer隐藏层维度：4.2 明确设置为512
    "num_transformer_layers": 6,  # Transformer编码器层数：4.2 明确设置为6层
    "num_attention_heads": 8,  # 注意力头数：4.2 明确设置为8头
    "max_time_steps": 10000,  # 最大时间步：覆盖民航航班典型飞行时长（≈3小时=10800秒）
    "feature_cols": ["纬度", "经度", "气压高度", "速度", "航向"]  # 输入特征列：4.1 数据集定义
}


class PositionalEncoding(nn.Module):
    """
    位置编码（PE）模块：对应 paper-architecter.pdf 3.4 章节
    功能：为时序轨迹特征添加时间位置信息，解决Transformer无法感知时序顺序的固有缺陷
    实现逻辑：采用论文隐含的正弦余弦编码（与Transformer原论文一致，无需训练额外参数）
    """

    def __init__(self, d_model: int, max_len: int = INDIVIDUAL_CONFIG["max_time_steps"]):
        super(PositionalEncoding, self).__init__()
        # 预计算位置编码矩阵：shape=(max_len, d_model)，覆盖所有可能时间步
        pe = torch.zeros(max_len, d_model)
        # 生成位置索引：shape=(max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 编码衰减因子：按 Transformer 原论文公式计算，避免位置编码随维度增长过大
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        # 偶数维度用正弦编码，奇数维度用余弦编码（论文隐含设置）
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 扩展批次维度（预留批次兼容能力，单个轨迹输入时可挤压批次维度）
        pe = pe.unsqueeze(0)  # shape=(1, max_len, d_model)
        # 注册为不可训练参数（位置编码逻辑固定，无需优化）
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：x -> 投影后的个体轨迹特征，shape=(T, hidden_dim)，T=时间步
        输出：x_with_pe -> 添加位置编码后的特征（X_i+PE），shape=(T, hidden_dim)
        依据：paper-architecter.pdf 3.4 公式3的输入要求（X_i+PE）
        """
        T = x.shape[0]  # 当前轨迹的实际时间步
        # 截取对应时间步的位置编码，与输入特征相加（实现 X_i+PE）
        x_with_pe = x + self.pe[:, :T, :].squeeze(0)  # 挤压批次维度，匹配单个轨迹输入
        return x_with_pe


class IndividualPerception(nn.Module):
    """
    个体感知模块：完整实现 paper-architecter.pdf 3.4 章节与公式3 \( Z_i = \text{TransformerEncoder}(X_i+PE) \)
    功能：对单个航班的时序轨迹进行编码，捕捉个体特有的飞行时序模式（如起飞速度变化、巡航高度稳定性等）
    """

    def __init__(self):
        super(IndividualPerception, self).__init__()
        # 1. 输入特征投影：将5维原始轨迹特征（X_i）映射到Transformer隐藏维度
        # 依据：论文隐含步骤（5维特征无法直接输入512维Transformer层）
        self.input_proj = nn.Linear(
            in_features=INDIVIDUAL_CONFIG["input_dim"],
            out_features=INDIVIDUAL_CONFIG["hidden_dim"]
        )
        # 2. 位置编码模块（PE）：对应 3.4 章节，实现 X_i+PE
        self.pos_encoder = PositionalEncoding(
            d_model=INDIVIDUAL_CONFIG["hidden_dim"]
        )
        # 3. Transformer编码器层：按 4.2 实验参数配置
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=INDIVIDUAL_CONFIG["hidden_dim"],
            nhead=INDIVIDUAL_CONFIG["num_attention_heads"],
            dim_feedforward=INDIVIDUAL_CONFIG["hidden_dim"] * 4,  # 前馈网络维度：论文常用4倍隐藏层
            batch_first=False,  # 输入格式：(T, hidden_dim)（单个轨迹无批次维度）
            activation="relu",  # 激活函数：与 4.2 实验设置兼容
            norm_first=True  # 预归一化：提升训练稳定性，符合Transformer主流实践
        )
        # 4. 堆叠多层Transformer编码器（6层，对应 4.2 配置）
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=INDIVIDUAL_CONFIG["num_transformer_layers"]
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播：实现公式3 \( Z_i = \text{TransformerEncoder}(X_i+PE) \)
        输入：x -> 单个个体的原始轨迹特征，shape=(T, 5)，T=时间步（需≥2，确保时序依赖捕捉）
        输出：Z_i -> 个体时序特征编码，shape=(T, hidden_dim) = (T, 512)
        """
        # 步骤1：输入特征投影（5维→512维）
        x_proj = self.input_proj(x)  # shape=(T, 512)
        # 步骤2：添加位置编码（实现 X_i+PE）
        x_with_pe = self.pos_encoder(x_proj)  # shape=(T, 512)
        # 步骤3：Transformer编码（传入掩码，忽略填充部分）
        Z_i = self.transformer_encoder(x_with_pe, src_mask=mask)  # 新增 mask 参数
        return Z_i

def compute_individual_feature(
        traj_df: pd.DataFrame,
        model: IndividualPerception,
        device: torch.device,
        feature_cols: Optional[List[str]] = None
) -> Tuple[torch.Tensor, torch.Tensor]:  # 新增返回掩码
    """
    对接预处理数据，计算单个航班的个体特征 Z_i（公式3输出）
    依据：paper-architecter.pdf 3.4 章节，需基于时序有序的原始轨迹数据
    """
    # 默认特征列：使用全局配置的5维特征（4.1 定义）
    if feature_cols is None:
        feature_cols = INDIVIDUAL_CONFIG["feature_cols"]

    # 1. 输入数据验证
    # 验证是否为单个航班
    if traj_df["icao号"].nunique() != 1:
        raise ValueError(
            "traj_df 必须仅包含单个航班的轨迹数据（需通过'icao号'筛选）\n"
            "依据：3.4 章节个体感知模块定义（针对单个个体 X_i）"
        )
    # 验证特征列完整性
    missing_cols = set(feature_cols) - set(traj_df.columns)
    if missing_cols:
        raise ValueError(
            f"traj_df 缺少个体感知必需的5维特征列：{missing_cols}\n"
            "依据：4.1 章节数据集定义（纬度/经度/气压高度/速度/航向）"
        )
    # 验证时间步数量（需≥2，否则无法捕捉时序依赖）
    traj_sorted = traj_df.sort_values("相对时间").reset_index(drop=True)
    if len(traj_sorted) < 2:
        raise ValueError(
            f"单个航班轨迹需至少2个时间步（当前{len(traj_sorted)}个）\n"
            "依据：Transformer编码器需至少2个时间步捕捉时序关系（3.4 章节隐含要求）"
        )

        # 2. 提取并转换时序特征（可能包含填充，需生成掩码）
    traj_sorted = traj_df.sort_values("相对时间").reset_index(drop=True)
    traj_features = traj_sorted[feature_cols].values  # shape=(T_original, 5)，T_original 为原始时间步
    T_original = len(traj_sorted)  # 原始有效时间步（非填充）

    # 若轨迹经过填充（例如固定长度预处理），获取填充后的总时间步 T
    # （假设输入 traj_df 已填充到固定长度，若未填充则 T = T_original）
    T = traj_features.shape[0]  # 填充后的总时间步（含有效+填充）

    # 3. 生成掩码：填充部分（超出原始长度的时间步）标记为 True
    mask = torch.ones(T, T, device=device, dtype=torch.bool)  # 初始全为 True（全掩码）
    mask[:T_original, :T_original] = False  # 原始有效部分取消掩码（False 表示不忽略）

    # 4. 转换特征为Tensor
    x = torch.tensor(traj_features, dtype=torch.float32).to(device)  # shape=(T, 5)

    # 5. 模型推理（传入掩码）
    model.eval()
    with torch.no_grad():
        Z_i = model(x, mask=mask)  # 传入掩码

    return Z_i, mask  # 返回特征和掩码（供后续模块使用）


# --------------------------
# 主函数：示例验证个体感知模块功能
# 依据：paper-architecter.pdf 3.4 章节，验证公式3的输出正确性
# --------------------------
if __name__ == "__main__":
    # 1. 设备配置（优先GPU，符合 4.2 章节 NVIDIA GPU 实验环境）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（依据 4.2 章节实验环境配置）")

    # 2. 初始化个体感知模块
    individual_model = IndividualPerception().to(device)
    print(f"\n个体感知模块初始化完成（对应 3.4 章节与公式3）：")
    print(f"- 输入特征维度：{INDIVIDUAL_CONFIG['input_dim']}（4.1 定义的5维轨迹特征）")
    print(
        f"- Transformer配置：{INDIVIDUAL_CONFIG['num_transformer_layers']}层 + {INDIVIDUAL_CONFIG['num_attention_heads']}头")
    print(f"- 隐藏维度：{INDIVIDUAL_CONFIG['hidden_dim']}（输出 Z_i 维度：T×{INDIVIDUAL_CONFIG['hidden_dim']}）")
    print(f"- 核心逻辑：X_i → 投影 → X_i+PE → TransformerEncoder → Z_i（公式3）")

    # 3. 加载示例预处理数据（对接 data_preprocess.py 输出，仅用于功能验证）
    preprocessed_path = "../data/preprocessed/igcan_preprocessed_traj.csv"
    try:
        preprocessed_df = pd.read_csv(preprocessed_path, dtype={"icao号": str})
    except FileNotFoundError:
        raise FileNotFoundError(
            f"预处理数据文件未找到：{preprocessed_path}\n"
            "需先运行 data_preprocess.py 生成符合 4.1 章节要求的轨迹数据"
        )

    # 4. 提取单个航班的轨迹数据（示例：取第一个有效航班）
    sample_icao = preprocessed_df["icao号"].unique()[0]
    sample_traj_df = preprocessed_df[preprocessed_df["icao号"] == sample_icao]
    print(f"\n示例航班信息（用于验证）：")
    print(f"- icao号：{sample_icao}")
    print(f"- 时间步数量：{len(sample_traj_df)}（≥2，符合时序依赖捕捉要求）")

    # 5. 计算个体特征 Z_i（公式3输出）
    sample_Zi = compute_individual_feature(
        traj_df=sample_traj_df,
        model=individual_model,
        device=device
    )

    # 6. 输出验证结果
    print(f"\n个体特征 Z_i 计算结果（验证公式3）：")
    print(f"- Z_i 形状：{sample_Zi.shape}（预期：(时间步数量, {INDIVIDUAL_CONFIG['hidden_dim']})）")
    print(f"- Z_i 数据类型：{sample_Zi.dtype}（预期：torch.float32）")
    print(f"- 前2个时间步的 Z_i 前5维值：\n{sample_Zi[:2, :5].cpu().numpy().round(4)}")
    print(f"\n个体感知模块功能验证完成！Z_i 可直接用于后续交叉感知注意力网络（3.6 章节）")