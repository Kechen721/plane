import os

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# 1. 核心参数配置（100%匹配论文定义）
# 依据：
# - paper-architecter.pdf 4.1：轨迹为5维特征（纬度/经度/气压高度/速度/航向）
# - paper-architecter.pdf 4.2：群体最大大小10、预测窗口比例（前70%历史→后30%未来）
# - presentation.pdf：输入轨迹 \(X_i \in \mathbb{R}^{T \times d}\)（d=5，T为时间步）
# --------------------------
IGCAN_DATA_CONFIG = {
    "traj_feature_cols": ["纬度", "经度", "气压高度", "速度", "航向"],  # 4.1章节5维轨迹特征
    "pred_window_ratio": 0.3,  # 3.6章节L_pred需“历史轨迹→未来轨迹”，后30%为未来
    "max_group_size": 10,  # 4.2章节实验设置：群体最大含10个轨迹
    "feature_dim": 5,  # 4.1章节轨迹特征维度
    "label_col": "anomaly_label"  # 异常标签列名（0=正常，1=异常，4.1章节标注异常场景）
}


def load_group_dict(group_result_path: str) -> Dict[int, List[str]]:
    print(f"\n📌 开始解析文件：{group_result_path}")
    # 1. 读取CSV时显式配置参数，确保正确识别双引号和编码
    group_df = pd.read_csv(
        group_result_path,
        encoding="utf-8-sig",  # 处理带BOM的UTF-8文件（避免首行异常）
        quotechar='"',  # 明确双引号为字符串包裹符（关键）
        dtype={"群体ID": int, "icao号": str, "icao号列表": str}  # 确保列类型正确
    )
    print(f"✅ 读取到CSV总行数：{len(group_df)}（应≈1060，对应1060个个体）")

    group_dict = {}
    # 2. 遍历每一行，打印解析过程（重点看群体0）
    for idx, row in group_df.iterrows():
        group_id = row["群体ID"]
        icao_list_raw = row["群体内icao列表"]  # 原始列表字符串
        icao_current = row["icao号"]  # 当前个体的icao
        # 拆分列表（去空格+去引号）
        icaos = [x.strip().strip('"') for x in icao_list_raw.split(",") if x.strip()]

        # 调试日志：打印关键信息（重点关注群体0）
        if group_id == 0 or idx < 5:  # 打印群体0和前5行，快速定位
            print(
                f"行{idx}：群体ID={group_id}，当前icao={icao_current}，原始列表={icao_list_raw[:50]}...，拆分后={icaos[:5]}...（共{len(icaos)}个）")

        # 构建群体字典（避免重复覆盖：只保留第一次读取到的完整列表）
        if group_id not in group_dict:
            group_dict[group_id] = icaos
        else:
            # 若已存在，比较列表长度，保留更长的（避免旧记录覆盖）
            if len(icaos) > len(group_dict[group_id]):
                group_dict[group_id] = icaos
                print(f"⚠️  群体{group_id}：更新为更长列表（原{len(group_dict[group_id])}个→新{len(icaos)}个）")

    # 3. 打印最终群体字典统计
    print(f"\n✅ 解析后群体字典：共{len(group_dict)}个群体")
    for g_id, icaos in group_dict.items():
        print(f"群体{g_id}：成员数={len(icaos)}，前5个={icaos[:5]}...")

    return group_dict


    # 1. 读取分组文件，指定正确的列名（需与 similarity_grouping.py 生成的列名一致）
    try:
        # 关键：确认列名是否为 "icao号列表"（之前修改的统一列名），而非 "群体内icao列表"
        group_df = pd.read_csv(
            group_result_path,
            dtype={"群体ID": int, "icao号": str, "icao号列表": str}  # 明确列类型
        )
    except KeyError as e:
        raise ValueError(f"群体分组文件缺少必需列：{e}，请确认列名与 similarity_grouping.py 一致（应为'icao号列表'）")

    group_dict = {}
    for _, row in group_df.iterrows():
        group_id = row["群体ID"]
        # 2. 解析群体内icao列表：去除双引号、空格，拆分逗号
        icao_list_str = str(row["icao号"]).strip()  # 转字符串+去前后空格
        # 去除双引号（若存在）
        if icao_list_str.startswith('"') and icao_list_str.endswith('"'):
            icao_list_str = icao_list_str[1:-1]  # 去掉首尾引号
        # 拆分并去空格（处理可能的空格，如 "7811F0, FFFF30"）
        group_icaos = [icao.strip() for icao in icao_list_str.split(",") if icao.strip()]

        # 3. 避免重复添加群体（若同一group_id对应多条记录，取最新）
        group_dict[group_id] = group_icaos

    # 4. 验证加载结果（添加调试信息）
    total_individuals = sum(len(icaos) for icaos in group_dict.values())
    print(f"✅ 群体字典加载验证：")
    print(f" - 群体数：{len(group_dict)}")
    print(f" - 总个体数：{total_individuals}")
    print(f" - 示例群体（ID=0）的icao列表：{group_dict.get(0, [])[:5]}...")  # 打印前5个验证

    # 检查是否存在群体数与个体数不匹配的异常（如4个群体却有1060个个体）
    if len(group_dict) < 10 and total_individuals > 1000:
        raise Warning(f"⚠️  群体字典可能加载异常：仅{len(group_dict)}个群体却包含{total_individuals}个个体，建议检查分组文件路径是否正确（是否加载了旧文件）")

    return group_dict


def find_icao_group(icao: str, group_dict: Dict[int, List[str]]) -> Tuple[int, List[str]]:
    # icao_clean = icao.strip()
    # # 调试：打印待查找的icao和所有群体的关键信息
    # print(f"\n🔍 查找 icao={icao_clean}：")
    # print(f" - 群体字典共 {len(group_dict)} 个群体")
    # for group_id, group_icaos in group_dict.items():
    #     # 打印每个群体的前5个icao，快速定位
    #     print(f"   群体{group_id}：{group_icaos[:5]}...（共{len(group_icaos)}个）")
    #     if icao_clean in group_icaos:
    #         print(f"✅ 找到：icao={icao_clean} 属于群体{group_id}")
    #         return group_id, group_icaos
    # raise ValueError(f"❌ 航班 icao={icao} 未找到所属群体...")
    """
    找到指定icao所属的群体ID和群体内所有icao列表
    依据：paper-architecter.pdf 3.1章节问题定义，每个个体X_i对应唯一群体G_i
    """
    for group_id, group_icaos in group_dict.items():
        # print(icao,"***********",group_icaos,"\n");
        if icao in group_icaos:
            return group_id, group_icaos
    raise ValueError(
        (f"航班 icao={icao} 未找到所属群体，"
         f"请检查群体分组结果是否包含该航班（3.3章节相似度分组需覆盖所有有效轨迹）")
    )


class IGCANDataset(Dataset):
    """
    IGCAN专用Dataset类：按“个体轨迹X_i + 群体轨迹集合{X_j} + 真实标签 + 未来轨迹”组织数据
    依据：
    - paper-architecter.pdf 3.1章节问题定义（X_i为个体轨迹，G_i为所属群体）
    - paper-architecter.pdf 3.6章节损失函数需求（未来轨迹用于L_pred，标签用于L_anomaly）
    """

    def __init__(
            self,
            preprocessed_traj_path: str,
            group_result_path: str,
            label_path: str,
            device: torch.device
    ):
        """
        初始化：加载预处理轨迹、群体字典、真实标签，预处理数据格式
        参数：
            preprocessed_traj_path：预处理轨迹数据路径（统一点数后，3.5章节时序对齐要求）
            group_result_path：群体分组结果路径（3.3章节输出）
            label_path：异常标签数据路径（4.1章节标注的正常/异常标签）
            device：数据加载目标设备（GPU/CPU，4.2章节NVIDIA GPU实验环境）
        """
        # 1. 加载预处理轨迹数据（确保时序对齐，时间步一致）
        try:
            self.traj_df = pd.read_csv(preprocessed_traj_path, dtype={"icao号": str})
        except FileNotFoundError:
            raise FileNotFoundError(
                (f"预处理轨迹文件 {preprocessed_traj_path} 未找到，"
                 f"需先运行 data_preprocess.py 生成（4.1章节数据预处理流程）")
            )

        # 2. 加载群体字典（群体ID→群体内icao列表）
        self.group_dict = load_group_dict(group_result_path)

        # 3. 加载真实异常标签（0=正常，1=异常，3.6章节二分类需求）
        try:
            self.label_df = pd.read_csv(label_path, dtype={"icao号": str})
        except FileNotFoundError:
            raise FileNotFoundError(
                (f"标签文件 {label_path} 未找到，"
                 f"需提供含'icao号'和'{IGCAN_DATA_CONFIG['label_col']}'的标签数据（4.1章节标注异常场景）")
            )

        # 4. 验证标签完整性（确保每个轨迹都有标签）
        self.valid_icaos = list(set(self.traj_df["icao号"].unique()) & set(self.label_df["icao号"].unique()))
        if len(self.valid_icaos) == 0:
            raise ValueError("预处理轨迹与标签数据无重叠icao，需确保两者的'icao号'格式一致")

        # 5. 设备配置（4.2章节GPU训练要求）
        self.device = device

    def __len__(self) -> int:
        """返回有效样本数（每个样本对应一个个体轨迹）"""
        return len(self.valid_icaos)

    def _split_history_future(self, traj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        拆分轨迹为“历史轨迹”（用于模型输入X_i）和“未来轨迹”（用于L_pred计算）
        依据：paper-architecter.pdf 3.6章节L_pred定义，用前(1-ratio)历史预测后ratio未来
        """
        T = traj.shape[0]
        T_future = int(T * IGCAN_DATA_CONFIG["pred_window_ratio"])
        T_history = T - T_future

        # 确保有足够时间步拆分（至少1个未来步）
        if T_future < 1:
            T_future = 1
            T_history = max(1, T - T_future)

        history_traj = traj[:T_history, :]  # 前T_history步：模型输入X_i
        future_traj = traj[-T_future:, :]  # 后T_future步：L_pred的真实值
        return history_traj, future_traj

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        按索引获取单个样本：个体轨迹X_i + 群体轨迹{X_j} + 标签 + 未来轨迹
        返回格式：
            - "X_i": 个体历史轨迹，shape=(T_history, feature_dim)
            - "group_trajs": 群体轨迹集合，shape=(group_size, T_history, feature_dim)
            - "anomaly_label": 异常标签，shape=(1,)
            - "future_traj": 个体未来轨迹（用于L_pred），shape=(T_future, feature_dim)
        """
        # 1. 获取当前个体的icao
        icao_i = self.valid_icaos[idx]

        # 2. 加载个体完整轨迹（按相对时间排序，确保时序一致，3.4章节个体感知模块需求）
        icao_traj_df = self.traj_df[self.traj_df["icao号"] == icao_i].sort_values("相对时间")
        icao_traj = icao_traj_df[IGCAN_DATA_CONFIG["traj_feature_cols"]].values  # (T, 5)

        # 3. 拆分个体的历史轨迹（X_i）和未来轨迹（用于L_pred）
        X_i_history, future_traj = self._split_history_future(icao_traj)
        T_history = X_i_history.shape[0]

        # 4. 加载个体所属群体的所有轨迹（{X_j}，j∈G_i）
        _, group_icaos = find_icao_group(icao_i, self.group_dict)
        group_trajs = []
        for icao_j in group_icaos:
            # 加载群体内单个轨迹j
            icao_j_df = self.traj_df[self.traj_df["icao号"] == icao_j].sort_values("相对时间")
            icao_j_traj = icao_j_df[IGCAN_DATA_CONFIG["traj_feature_cols"]].values  # (T, 5)
            # 拆分轨迹j的历史部分（与X_i的历史时间步一致，3.5章节群体感知模块时序对齐要求）
            icao_j_history, _ = self._split_history_future(icao_j_traj)
            # 确保群体轨迹时间步与个体一致（统一点数预处理保障，3.5章节Z_g计算需求）
            if icao_j_history.shape[0] != T_history:
                raise ValueError(
                    (f"群体内轨迹 icao={icao_j} 历史时间步={icao_j_history.shape[0]} "
                     f"与个体 icao={icao_i} 历史时间步={T_history} 不一致，"
                     f"需重新运行统一点数预处理（3.5章节群体时序对齐要求）")
                )
            group_trajs.append(icao_j_history)

        # 5. 处理群体轨迹维度（不足max_group_size时用0填充，4.2章节实验设置）
        group_size = len(group_trajs)
        if group_size < IGCAN_DATA_CONFIG["max_group_size"]:
            # 填充0矩阵（形状：(max_group_size - group_size, T_history, 5)）
            pad_trajs = np.zeros((
                IGCAN_DATA_CONFIG["max_group_size"] - group_size,
                T_history,
                IGCAN_DATA_CONFIG["feature_dim"]
            ))
            group_trajs = np.concatenate([group_trajs, pad_trajs], axis=0)
        else:
            group_trajs = group_trajs[:IGCAN_DATA_CONFIG["max_group_size"]]  # 截断至最大群体大小

        # 6. 加载个体的真实异常标签（0=正常，1=异常，3.6章节L_anomaly需求）
        anomaly_label = self.label_df[self.label_df["icao号"] == icao_i][IGCAN_DATA_CONFIG["label_col"]].values[0]

        # 7. 转换为Tensor并移动到目标设备（4.2章节GPU训练要求）
        sample = {
            "X_i": torch.tensor(X_i_history, dtype=torch.float32).to(self.device),
            "group_trajs": torch.tensor(group_trajs, dtype=torch.float32).to(self.device),
            "anomaly_label": torch.tensor(anomaly_label, dtype=torch.float32).unsqueeze(0).to(self.device),  # (1,)
            "future_traj": torch.tensor(future_traj, dtype=torch.float32).to(self.device),
            "icao_i": icao_i  # 保留icao用于调试
        }

        return sample


def igcan_collate_fn(batch_data: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    处理变长轨迹的批量拼接：
    1. 对每个批次的个体轨迹（X_i）和群体轨迹（group_trajs）填充到批次内最大长度
    2. 生成掩码（mask）标记有效时间步（1=有效，0=填充）
    """
    # --------------------------
    # 1. 提取批次数据并计算最大长度
    # --------------------------
    X_i_list = [item["X_i"] for item in batch_data]  # 个体历史轨迹：[(T1,5), (T2,5), ...]
    group_trajs_list = [item["group_trajs"] for item in batch_data]  # 群体轨迹：[(G1,T1,5), (G2,T2,5), ...]
    y_i_list = [item["future_traj"] for item in batch_data]  # 未来轨迹标签（假设长度固定，若不固定也需填充）
    label_list = [item["anomaly_label"] for item in batch_data]  # 异常标签

    # 计算个体轨迹的最大时间步（用于填充）
    max_T = max([x.shape[0] for x in X_i_list])
    # 计算群体大小的最大值（若群体大小不固定，也需填充）
    max_G = max([g.shape[0] for g in group_trajs_list])

    # --------------------------
    # 2. 填充个体轨迹并生成掩码
    # --------------------------
    X_i_padded = []
    X_i_mask = []  # 个体轨迹掩码：(batch_size, max_T)，1=有效，0=填充
    for x in X_i_list:
        T = x.shape[0]
        # 填充到max_T（用0填充，填充在末尾或开头均可，建议末尾）
        pad_length = max_T - T
        x_padded = torch.cat([x, torch.zeros(pad_length, x.shape[1], device=x.device)], dim=0)
        # 生成掩码：前T个时间步有效（1），后pad_length个无效（0）
        mask = torch.cat([torch.ones(T, device=x.device), torch.zeros(pad_length, device=x.device)], dim=0)
        X_i_padded.append(x_padded)
        X_i_mask.append(mask)

    # --------------------------
    # 3. 填充群体轨迹并生成掩码
    # --------------------------
    group_trajs_padded = []
    group_mask = []  # 群体轨迹掩码：(batch_size, max_G, max_T)，1=有效，0=填充
    for g in group_trajs_list:
        G, T_g, _ = g.shape
        # 填充群体大小到max_G（用全0轨迹填充）
        pad_G = max_G - G
        g_padded = torch.cat([g, torch.zeros(pad_G, T_g, g.shape[2], device=g.device)], dim=0)
        # 对每个群体轨迹填充时间步到max_T
        g_padded_time = []
        g_mask = []
        for traj in g_padded:
            T_traj = traj.shape[0]
            pad_T = max_T - T_traj
            traj_padded = torch.cat([traj, torch.zeros(pad_T, traj.shape[1], device=traj.device)], dim=0)
            traj_mask = torch.cat([torch.ones(T_traj, device=traj.device), torch.zeros(pad_T, device=traj.device)], dim=0)
            g_padded_time.append(traj_padded)
            g_mask.append(traj_mask)
        # 堆叠群体内所有轨迹的填充结果
        g_padded_time = torch.stack(g_padded_time, dim=0)  # (max_G, max_T, 5)
        g_mask = torch.stack(g_mask, dim=0)  # (max_G, max_T)
        group_trajs_padded.append(g_padded_time)
        group_mask.append(g_mask)

    # --------------------------
    # 4. 拼接所有数据为批量张量
    # --------------------------
    return {
        "X_i": torch.stack(X_i_padded, dim=0),  # (batch_size, max_T, 5)
        "X_i_mask": torch.stack(X_i_mask, dim=0),  # (batch_size, max_T)
        "group_trajs": torch.stack(group_trajs_padded, dim=0),  # (batch_size, max_G, max_T, 5)
        "group_mask": torch.stack(group_mask, dim=0),  # (batch_size, max_G, max_T)
        "y_i": torch.stack(y_i_list, dim=0),  # 若y_i长度不固定，需同样填充
        "label": torch.stack(label_list, dim=0)
    }

# --------------------------
# 3. 主函数：验证Dataset与DataLoader功能（严格匹配论文逻辑）
# 依据：paper-architecter.pdf 4.2章节实验设置（批次大小32，GPU训练）
# --------------------------
if __name__ == "__main__":
    # 1. 设备配置（4.2章节NVIDIA GPU实验环境）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}（符合paper-architecter.pdf 4.2章节实验设置）")

    # 2. 数据路径配置（需根据项目目录调整，匹配论文4.1章节数据集存储逻辑）
    preprocessed_traj_path = "../data/preprocessed/igcan_preprocessed_traj.csv"
    group_result_path = "../data/preprocessed/igcan_groups.csv"
    label_path = "../data/preprocessed/igcan_anomaly_labels.csv"  # 含icao号和anomaly_label的标签文件

    # 3. 初始化IGCAN Dataset
    try:
        igcan_dataset = IGCANDataset(
            preprocessed_traj_path=preprocessed_traj_path,
            group_result_path=group_result_path,
            label_path=label_path,
            device=device
        )
    except Exception as e:
        raise RuntimeError(f"Dataset初始化失败：{str(e)}") from e

    print(f"\nIGCAN Dataset初始化完成：")
    print(f"- 有效样本数：{len(igcan_dataset)}（每个样本对应1个个体轨迹）")
    print(f"- 个体轨迹X_i格式：(T_history, {IGCAN_DATA_CONFIG['feature_dim']})（3.4章节个体感知输入）")
    print(
        f"- 群体轨迹X_j格式：({IGCAN_DATA_CONFIG['max_group_size']}, T_history, {IGCAN_DATA_CONFIG['feature_dim']})（3.5章节群体感知输入）")
    print(f"- 异常标签格式：(1,)（3.6章节L_anomaly输入）")
    print(f"- 未来轨迹格式：(T_future, {IGCAN_DATA_CONFIG['feature_dim']})（3.6章节L_pred输入）")

    # 4. 初始化DataLoader（批次加载，4.2章节实验设置批次大小32）
    batch_size = 32  # 4.2章节实验设置
    igcan_dataloader = DataLoader(
        dataset=igcan_dataset,
        batch_size=batch_size,
        shuffle=True,  # 训练集打乱，符合4.2章节训练逻辑
        collate_fn=igcan_collate_fn
    )

    # 5. 测试批次加载
    print(f"\n测试DataLoader批次加载（批次大小={batch_size}）：")
    for batch_idx, batch_data in enumerate(igcan_dataloader):
        # 打印批次维度信息
        print(f"批次{batch_idx + 1} 维度验证：")
        print(f"  - X_i: {batch_data['X_i'].shape}（预期：({batch_size}, T_history, 5)）")
        print(
            f"  - group_trajs: {batch_data['group_trajs'].shape}（预期：({batch_size}, {IGCAN_DATA_CONFIG['max_group_size']}, T_history, 5)）")
        print(f"  - anomaly_label: {batch_data['anomaly_label'].shape}（预期：({batch_size}, 1)）")
        print(f"  - future_traj: {batch_data['future_traj'].shape}（预期：({batch_size}, T_future, 5)）")

        # 验证数据类型与设备
        assert batch_data['X_i'].device == device, "X_i未加载到目标设备"
        assert batch_data['group_trajs'].dtype == torch.float32, "group_trajs数据类型错误"
        print(f"  - 数据设备：{batch_data['X_i'].device}，数据类型：{batch_data['X_i'].dtype}（符合4.2章节GPU训练要求）")

        # 仅测试1个批次（避免冗余）
        break

    print(f"\nDataset与DataLoader验证完成！可直接用于IGCAN模型训练（4.2章节实验流程）")