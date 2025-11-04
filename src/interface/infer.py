import torch
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import warnings
import os
warnings.filterwarnings('ignore')

# --------------------------
# 1. 导入核心依赖（仅使用论文相关模块，确保推理逻辑与训练一致）
# 依据：
# - paper-architecter.pdf 3.2 模型架构：依赖IGCAN主体类，复用训练时的模块结构
# - paper-architecter.pdf 4.2 实验设置：设备配置、模型参数与训练保持一致
# - paper-architecter.pdf 4.1 数据格式：新轨迹需为5维特征（纬度/经度/气压高度/速度/航向）
# --------------------------
from src.train_val.config import igcan_config  # 统一参数（隐藏维度512、预测窗口0.3等）
from src.model.igcan import IGCAN  # IGCAN主体模型（与训练时完全一致）
from src.data_processing.dataset import IGCAN_DATA_CONFIG  # 数据格式配置（5维特征列名）


def load_best_model(checkpoint_path: str = "../saved_models/igcan_best_val_model.pth") -> Tuple[IGCAN, torch.device]:
    """
    加载训练好的最优模型（论文4.3章节“验证集性能最优模型”）
    依据：paper-architecter.pdf 4.2 章节模型参数，确保权重恢复后结构与训练一致
    参数：
        checkpoint_path：最优模型checkpoint路径（默认训练时保存的最优模型路径）
    返回：
        model：加载权重后的IGCAN模型（推理模式）
        device：模型运行设备（优先GPU，符合4.2章节NVIDIA GPU设置）
    """
    # 1. 设备配置（与训练一致，优先GPU）
    device = igcan_config.training["device"]
    print(f"推理设备：{device}（符合 paper-architecter.pdf 4.2 章节实验环境）")

    # 2. 验证模型文件存在
    if not checkpoint_path.endswith(".pth"):
        raise ValueError(f"模型文件格式错误：{checkpoint_path}，需为.pth格式（训练时保存的checkpoint）")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"最优模型文件未找到：{checkpoint_path}\n"
            "需先运行 train.py 生成验证集最优模型（参考 paper-architecter.pdf 4.3 章节消融研究逻辑）"
        )

    # # 3. 初始化IGCAN模型（参数与训练完全一致）
    # model = IGCAN(
    #     input_feature_dim=igcan_config.model["input_feature_dim"],  # 5维（4.1章节）
    #     hidden_dim=igcan_config.model["transformer_hidden_dim"],  # 512（4.2章节）
    #     num_layers=igcan_config.model["transformer_layers"],  # 6层（4.2章节）
    #     num_heads=igcan_config.model["transformer_heads"],  # 8头（4.2章节）
    #     dropout_rate=igcan_config.model["dropout_rate"],  # 0.1（正则化）
    #     max_group_size=igcan_config.model["max_group_size"]  # 10（群体大小）
    # ).to(device)
    model = IGCAN(
        # 移除所有多余参数，使用默认配置
        group_result_path=igcan_config.data["group_result_path"]  # 可选
    ).to(device)

    # 4. 加载模型权重与配置
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    # 验证模型配置一致性（避免加载错误权重）
    loaded_config = checkpoint.get("config", {})
    if loaded_config and loaded_config["model"]["hidden_dim"] != igcan_config.model["transformer_hidden_dim"]:
        raise ValueError(
            f"模型配置不匹配：checkpoint隐藏维度={loaded_config['model']['hidden_dim']}，"
            f"当前配置隐藏维度={igcan_config.model['transformer_hidden_dim']}（需与训练时一致）"
        )

    # 5. 切换为推理模式（关闭dropout、冻结参数）
    model.eval()
    print(f"✅ 最优模型加载完成（checkpoint：{os.path.basename(checkpoint_path)}）")
    print(
        f"- 模型结构：{igcan_config.model['transformer_layers']}层Transformer × {igcan_config.model['transformer_heads']}头，隐藏维度={igcan_config.model['transformer_hidden_dim']}")
    return model, device


def preprocess_new_traj(new_traj_df: pd.DataFrame) -> torch.Tensor:
    """
    预处理新轨迹数据（单条航班轨迹），确保符合模型输入要求
    依据：paper-architecter.pdf 4.1 章节数据格式、3.4 章节时序要求
    参数：
        new_traj_df：新轨迹DataFrame，需包含“相对时间”+5维特征列（纬度/经度/气压高度/速度/航向）
    返回：
        X_i：预处理后的个体历史轨迹，shape=(1, T_history, 5)（1=单样本批次，T_history=历史时间步）
    """
    # 1. 验证必需列（相对时间+5维特征）
    required_cols = ["相对时间"] + IGCAN_DATA_CONFIG["traj_feature_cols"]
    missing_cols = set(required_cols) - set(new_traj_df.columns)
    if missing_cols:
        raise ValueError(
            f"新轨迹缺少必需列：{missing_cols}\n"
            f"需包含：'相对时间'（时序排序） + {IGCAN_DATA_CONFIG['traj_feature_cols']}（4.1章节5维特征）"
        )

    # 2. 按相对时间排序（确保时序正确性，3.4章节个体感知模块要求）
    new_traj_sorted = new_traj_df.sort_values("相对时间").reset_index(drop=True)
    if len(new_traj_sorted) < 2:
        raise ValueError(
            f"新轨迹时间步不足（当前{len(new_traj_sorted)}个），需≥2个时间步（Transformer需捕捉时序依赖，3.4章节隐含要求）"
        )

    # 3. 提取5维特征并转换格式
    traj_features = new_traj_sorted[IGCAN_DATA_CONFIG["traj_feature_cols"]].values  # (T, 5)
    # 拆分历史轨迹（用于预测未来）：与训练一致，用前(1-0.3)=70%作为历史
    T = traj_features.shape[0]
    T_history = int(T * (1 - igcan_config.loss["pred_window_ratio"]))
    if T_history < 2:  # 确保历史轨迹至少2个时间步
        T_history = max(2, T - 1)  # 至少保留1个未来步
    X_i_history = traj_features[:T_history, :]  # (T_history, 5)

    # 4. 转换为Tensor并扩展批次维度（模型输入需批次维度）
    X_i = torch.tensor(X_i_history, dtype=torch.float32).unsqueeze(0)  # (1, T_history, 5)
    print(f"✅ 新轨迹预处理完成：")
    print(f"- 原始时间步：{T} → 历史时间步（输入模型）：{T_history}")
    print(f"- 输入特征维度：{X_i.shape}（符合模型输入要求）")
    return X_i


def get_group_trajs_for_infer(
        new_traj_icao: Optional[str],
        preprocessed_df: pd.DataFrame,
        group_result_path: str = "../data/preprocessed/igcan_groups.csv"
) -> torch.Tensor:
    """
    为新轨迹获取所属群体的轨迹（推理时需群体特征Zg，符合3.5章节群体感知模块输入要求）
    依据：paper-architecter.pdf 3.3 章节群体分组逻辑，新轨迹需匹配历史相似群体
    参数：
        new_traj_icao：新轨迹的icao号（若为None，默认取第一个群体的轨迹）
        preprocessed_df：历史预处理轨迹数据（用于提取群体轨迹）
        group_result_path：群体分组结果路径（3.3章节输出）
    返回：
        group_trajs：新轨迹所属群体的轨迹，shape=(1, max_group_size, T_history, 5)（适配模型输入）
    """
    # 1. 加载群体分组结果
    group_df = pd.read_csv(group_result_path, dtype={"icao号列表": str})
    if new_traj_icao is not None:
        # 查找新轨迹所属群体（若提供icao号）
        group_row = None
        for _, row in group_df.iterrows():
            group_icaos = row["icao号列表"].split(",")
            if new_traj_icao in group_icaos:
                group_row = row
                break
        if group_row is None:
            print(f"警告：未找到icao={new_traj_icao}的所属群体，使用第一个群体的轨迹")
            group_row = group_df.iloc[0]
    else:
        # 未提供icao号，默认取第一个群体
        group_row = group_df.iloc[0]

    # 2. 提取群体内轨迹（按max_group_size截断，4.2章节设置）
    group_icaos = group_row["icao号列表"].split(",")[:igcan_config.model["max_group_size"]]
    group_trajs_list = []
    T_history = None  # 统一群体内轨迹的历史时间步（与新轨迹一致）
    for icao in group_icaos:
        # 提取群体内单个轨迹的历史部分
        icao_traj = preprocessed_df[preprocessed_df["icao号"] == icao].sort_values("相对时间")
        if len(icao_traj) < 2:
            continue  # 跳过时间步不足的轨迹
        icao_features = icao_traj[IGCAN_DATA_CONFIG["traj_feature_cols"]].values
        # 统一历史时间步（与新轨迹的T_history一致，后续在推理时匹配）
        if T_history is None:
            T_history = icao_features.shape[0]  # 暂用第一个轨迹的时间步，后续推理时调整
        group_trajs_list.append(icao_features[:T_history, :])  # (T_history, 5)

    # 3. 填充群体轨迹至max_group_size（不足时用0填充）
    while len(group_trajs_list) < igcan_config.model["max_group_size"]:
        group_trajs_list.append(np.zeros_like(group_trajs_list[0]) if group_trajs_list else np.zeros((5, 5)))
    group_trajs_np = np.stack(group_trajs_list, axis=0)  # (max_group_size, T_history, 5)
    # 扩展批次维度
    group_trajs = torch.tensor(group_trajs_np, dtype=torch.float32).unsqueeze(0)  # (1, max_group_size, T_history, 5)
    print(f"✅ 群体轨迹准备完成：")
    print(f"- 群体内有效航班数：{len(group_icaos)} → 填充至：{igcan_config.model['max_group_size']}（4.2章节设置）")
    print(f"- 群体轨迹维度：{group_trajs.shape}（符合群体感知模块输入）")
    return group_trajs


def infer_new_traj(
        model: IGCAN,
        new_traj_df: pd.DataFrame,
        device: torch.device,
        new_traj_icao: Optional[str] = None,
        preprocessed_hist_path: str = "../data/preprocessed/igcan_preprocessed_traj.csv"
) -> Dict[str, np.ndarray]:
    """
    核心推理函数：输入新轨迹，输出异常概率与未来轨迹预测
    依据：paper-architecter.pdf 3.6 章节前向传播逻辑，输出p_anomaly（公式7）与pred_future（Lpred预测值）
    参数：
        model：加载好的IGCAN模型（推理模式）
        new_traj_df：新轨迹DataFrame（含相对时间+5维特征）
        device：模型运行设备
        new_traj_icao：新轨迹的icao号（用于匹配所属群体）
        preprocessed_hist_path：历史预处理轨迹路径（用于获取群体轨迹）
    返回：
        result：推理结果字典，含异常概率、未来轨迹、异常判断
    """
    # 1. 预处理新轨迹（获取个体历史轨迹X_i）
    X_i = preprocess_new_traj(new_traj_df).to(device)
    T_history = X_i.shape[1]

    # 2. 获取新轨迹所属群体的轨迹（获取群体特征Zg）
    preprocessed_hist_df = pd.read_csv(preprocessed_hist_path, dtype={"icao号": str})
    group_trajs = get_group_trajs_for_infer(
        new_traj_icao=new_traj_icao,
        preprocessed_df=preprocessed_hist_df
    ).to(device)
    # 调整群体轨迹的历史时间步与新轨迹一致
    group_trajs = group_trajs[:, :, :T_history, :]  # (1, max_group_size, T_history, 5)

    # 3. 模型推理（无梯度计算，节省资源）
    with torch.no_grad():
        # 前向传播：输出Fi（融合特征）、p_anomaly（异常概率）、pred_future（未来轨迹）
        _, p_anomaly, pred_future, _ = model(X_i, group_trajs, return_attn=False)

    # 4. 结果格式转换（Tensor→numpy，便于后续分析）
    anomaly_prob = p_anomaly.detach().cpu().numpy().flatten()[0]  # 异常概率（0~1）
    future_traj = pred_future.detach().cpu().numpy()[0]  # 未来轨迹（T_future, 5）
    # 异常判断（默认阈值0.5，可根据需求调整）
    is_anomaly = bool(anomaly_prob >= 0.5)

    # 5. 整理结果
    result = {
        "anomaly_probability": round(anomaly_prob, 4),  # 异常概率（保留4位小数）
        "is_anomaly": is_anomaly,  # 是否异常（二分类结果）
        "future_trajectory": future_traj.round(4),  # 未来轨迹预测（5维特征）
        "future_time_steps": future_traj.shape[0],  # 未来时间步数量
        "input_history_time_steps": T_history,  # 输入模型的历史时间步
        "feature_names": IGCAN_DATA_CONFIG["traj_feature_cols"]  # 特征列名（便于解读）
    }
    return result


# --------------------------
# 4. 主函数：示例推理流程（用户可直接运行，需准备新轨迹输入）
# --------------------------
def main(
        new_traj_path: str = "../data/infer/new_traj.csv",
        best_model_path: str = "../saved_models/igcan_best_val_model.pth"
) -> None:
    """
    示例：加载新轨迹→调用推理→打印结果
    参数：
        new_traj_path：新轨迹CSV路径（需包含“相对时间”+5维特征）
        best_model_path：最优模型checkpoint路径
    """
    print("=" * 80)
    print("IGCAN 模型推理流程（paper-architecter.pdf 3.6 章节）")
    print("=" * 80)

    # 1. 加载最优模型
    model, device = load_best_model(checkpoint_path=best_model_path)

    # 2. 加载新轨迹数据
    try:
        new_traj_df = pd.read_csv(new_traj_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"新轨迹文件未找到：{new_traj_path}\n"
            f"输入文件需包含列：'相对时间' + {IGCAN_DATA_CONFIG['traj_feature_cols']}（参考 4.1 章节数据格式）"
        )
    print(f"\n✅ 新轨迹数据加载完成：{new_traj_path}，共{len(new_traj_df)}条记录")

    # 3. 提取新轨迹的icao号（若CSV含“icao号”列）
    new_traj_icao = new_traj_df["icao号"].iloc[0] if "icao号" in new_traj_df.columns else None
    if new_traj_icao:
        print(f"- 新轨迹icao号：{new_traj_icao}")

    # 4. 执行推理
    print(f"\n🔍 开始推理...")
    result = infer_new_traj(
        model=model,
        new_traj_df=new_traj_df,
        device=device,
        new_traj_icao=new_traj_icao
    )

    # 5. 打印推理结果（论文风格输出）
    print(f"\n" + "=" * 80)
    print("IGCAN 推理结果（paper-architecter.pdf 3.6 章节异常预测）")
    print("=" * 80)
    print(f"1. 异常检测结果：")
    print(f"   - 异常概率：{result['anomaly_probability']}（0=正常，1=异常）")
    print(f"   - 异常判断：{'是' if result['is_anomaly'] else '否'}（判断阈值：0.5）")
    print(f"\n2. 未来轨迹预测结果（共{result['future_time_steps']}个时间步）：")
    future_df = pd.DataFrame(
        result["future_trajectory"],
        columns=result["feature_names"],
        index=[f"未来步_{i + 1}" for i in range(result["future_time_steps"])]
    )
    print(future_df.to_string())
    print(f"\n3. 推理配置：")
    print(f"   - 输入历史时间步：{result['input_history_time_steps']}")
    print(f"   - 群体轨迹数量：{igcan_config.model['max_group_size']}（4.2章节设置）")
    print(f"   - 模型设备：{device}")
    print("=" * 80)


# --------------------------
# 入口：运行示例推理
# --------------------------
if __name__ == "__main__":
    # 注意：用户需提前准备新轨迹CSV文件（示例路径：../data/infer/new_traj.csv）
    # 新轨迹CSV格式要求：
    # - 必需列：相对时间、纬度、经度、气压高度、速度、航向
    # - 需按时间顺序记录，至少2个时间步
    try:
        main()
    except Exception as e:
        print(f"\n❌ 推理过程出错：{str(e)}")
        raise