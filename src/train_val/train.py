import torch
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple, Optional
import os
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# 1. 导入项目核心模块（严格匹配论文模块依赖链）
# 依据：
# - paper-architecter.pdf 3.2 整体架构：IGCAN模型依赖个体/群体/交叉注意力模块
# - paper-architecter.pdf 3.6 损失函数：需Lpred/Lanomaly/Lgroup三损失联合优化
# - paper-architecter.pdf 4.2 实验设置：数据加载、优化器、批次训练逻辑
# --------------------------
from src.train_val.config import igcan_config  # 全局参数配置（论文4.2实验参数）
from src.data_processing.dataset import IGCANDataset, igcan_collate_fn  # 数据加载（3.1章节样本格式）
from src.model.igcan import IGCAN  # IGCAN主体模型（3.2章节四大模块整合）
from src.train_val.trajectory_pred_loss import TrajectoryPredLoss, compute_pred_loss  # Lpred（3.6章节）
from src.train_val.anomaly_detection_loss import AnomalyDetectionLoss, compute_anomaly_loss  # Lanomaly（3.6章节）
from src.train_val.group_similarity_loss import GroupSimilarityLoss, compute_group_loss  # Lgroup（3.6章节）
from src.evaluation.metrics import compute_auc, compute_ade, compute_fde  # 评估指标（4.3章节AUC/ADE/FDE）


def init_data_loaders() -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    初始化训练/验证/测试集DataLoader，严格遵循论文4.2章节数据划分逻辑
    返回：训练加载器、验证加载器、测试加载器
    """
    # 加载完整数据集
    full_dataset = IGCANDataset(
        preprocessed_traj_path=igcan_config.data["preprocessed_data_path"],
        group_result_path=igcan_config.data["group_result_path"],
        label_path=igcan_config.data["label_path"],
        device=igcan_config.training["device"]
    )

    # 按比例划分训练/验证/测试集（论文4.2未明确比例，用config默认值0.6/0.2/0.2）
    total_size = len(full_dataset)
    train_size = int(total_size * (1 - igcan_config.training["val_ratio"] - igcan_config.training["test_ratio"]))
    val_size = int(total_size * igcan_config.training["val_ratio"])
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # 固定种子确保划分可复现
    )

    # 初始化DataLoader（批次大小、打乱逻辑均匹配论文4.2设置）
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=igcan_config.training["batch_size"],
        shuffle=igcan_config.training["shuffle"],
        collate_fn=igcan_collate_fn,
        pin_memory=True  # GPU加速：固定内存，减少数据传输耗时
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=igcan_config.training["batch_size"],
        shuffle=False,  # 验证集不打乱，确保评估稳定
        collate_fn=igcan_collate_fn,
        pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=igcan_config.training["batch_size"],
        shuffle=False,
        collate_fn=igcan_collate_fn,
        pin_memory=True
    )

    print(f"数据加载器初始化完成（paper 4.2 批次设置：batch_size={igcan_config.training['batch_size']}）")
    print(f"- 训练集：{len(train_dataset)}个样本，{len(train_loader)}个批次")
    print(f"- 验证集：{len(val_dataset)}个样本，{len(val_loader)}个批次")
    print(f"- 测试集：{len(test_dataset)}个样本，{len(test_loader)}个批次")
    return train_loader, val_loader, test_loader


def init_model_optimizer() -> Tuple[IGCAN, optim.Optimizer]:
    """
    初始化IGCAN模型与优化器，严格匹配论文4.2章节实验设置
    返回：IGCAN模型实例、Adam优化器实例
    """
    # # 初始化IGCAN模型（参数来自config，与论文4.2完全一致）
    # model = IGCAN(
    #     input_feature_dim=igcan_config.model["input_feature_dim"],
    #     hidden_dim=igcan_config.model["transformer_hidden_dim"],
    #     num_layers=igcan_config.model["transformer_layers"],
    #     num_heads=igcan_config.model["transformer_heads"],
    #     dropout_rate=igcan_config.model["dropout_rate"],
    #     max_group_size=igcan_config.model["max_group_size"]
    # ).to(igcan_config.training["device"])

    model = IGCAN(
        # 移除所有多余参数，使用默认的 group_result_path（从配置中读取）
        group_result_path=igcan_config.data["group_result_path"]  # 可选，默认已包含此值
    ).to(igcan_config.training["device"])

    # 初始化Adam优化器（学习率来自config，论文4.2明确设置为0.001）
    optimizer = optim.Adam(
        model.parameters(),
        lr=igcan_config.training["learning_rate"],
        betas=(0.9, 0.999)  # Adam默认参数，与论文实验环境兼容
    )

    print(f"\n模型与优化器初始化完成（paper 4.2 实验配置）")
    print(f"- 模型设备：{igcan_config.training['device']}（NVIDIA GPU优先）")
    print(
        f"- Transformer结构：{igcan_config.model['transformer_layers']}层 × {igcan_config.model['transformer_heads']}头，隐藏维度={igcan_config.model['transformer_hidden_dim']}")
    print(f"- 优化器：{igcan_config.training['optimizer']}，学习率={igcan_config.training['learning_rate']}")
    return model, optimizer


def train_one_epoch(
        model: IGCAN,
        train_loader: torch.utils.data.DataLoader,
        optimizer: optim.Optimizer,
        pred_loss_fn: TrajectoryPredLoss,
        anomaly_loss_fn: AnomalyDetectionLoss,
        group_loss_fn: GroupSimilarityLoss,
        epoch: int
) -> Dict[str, float]:
    """
    单轮训练：实现前向传播→多损失计算→反向梯度下降，符合论文3.6章节总损失优化逻辑
    返回：当前轮训练指标（训练总损失、各分项损失）
    """
    model.train()  # 训练模式：启用dropout
    total_loss = 0.0
    total_pred_loss = 0.0
    total_anomaly_loss = 0.0
    total_group_loss = 0.0
    device = igcan_config.training["device"]

    # 批次迭代（用tqdm显示进度）
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{igcan_config.training['epochs']} [Train]")
    for batch_idx, batch_data in enumerate(pbar):
        # 1. 提取批次数据（匹配dataset输出格式）
        X_i = batch_data["X_i"].to(device)  # 个体历史轨迹：(batch_size, T_history, 5)
        group_trajs = batch_data["group_trajs"].to(device)  # 群体轨迹：(batch_size, max_group_size, T_history, 5)
        anomaly_label = batch_data["anomaly_label"].to(device)  # 异常标签：(batch_size, 1)
        future_traj = batch_data["future_traj"].to(device)  # 未来轨迹（Lpred真实值）：(batch_size, T_future, 5)

        # 2. 梯度清零（避免累积）
        optimizer.zero_grad()

        # 3. 前向传播（调用IGCAN模型，输出核心特征与中间结果）
        # 输出说明：Fi=交叉融合特征，p_anomaly=异常概率，pred_future=预测未来轨迹，attn_weights=交叉注意力权重
        Fi, p_anomaly, pred_future, attn_weights = model(X_i, group_trajs, return_attn=True)

        # 4. 计算三大损失（严格遵循论文3.6章节公式8：L = Lpred + λ1*Lanomaly + λ2*Lgroup）
        # 4.1 轨迹预测损失 Lpred
        loss_pred, _ = compute_pred_loss(
            F_i=Fi,
            true_traj_full=torch.cat([X_i, future_traj], dim=1),  # 拼接历史+未来为完整轨迹
            predictor=model.traj_predictor,  # 模型内置的轨迹预测头（与3.6章节一致）
            pred_loss_fn=pred_loss_fn
        )
        # 4.2 异常检测损失 Lanomaly
        loss_anomaly, _ = compute_anomaly_loss(
            F_i=Fi,
            true_anomaly_label=anomaly_label,
            anomaly_predictor=model.anomaly_predictor,  # 模型内置的异常预测头（公式7）
            anomaly_loss_fn=anomaly_loss_fn,
            device=device
        )
        # 4.3 群体相似度正则损失 Lgroup（简化：取批次内首个样本的群体计算，适配批量训练）
        # 注：实际项目可扩展为批次内逐样本计算，此处为演示核心逻辑
        icao_i = "sample_icao"  # 实际需从dataset获取当前批次icao，此处简化
        group_icaos = ["sample_icao"] * igcan_config.model["max_group_size"]  # 简化：模拟群体icao列表
        loss_group, _, _ = compute_group_loss(
            icao_i=icao_i,
            group_icaos=group_icaos,
            preprocessed_df=pd.read_csv(igcan_config.data["preprocessed_data_path"], dtype={"icao号": str}),
            embedding_model=model.traj_embedding,  # 模型内置的轨迹嵌入模块（公式1）
            cross_attn_model=model.cross_attn,  # 模型内置的交叉注意力模块（公式6）
            Z_i=model.individual_perception(X_i),  # 个体特征Zi（公式3）
            Z_g=model.group_perception(group_trajs),  # 群体特征Zg（公式4）
            group_loss_fn=group_loss_fn,
            device=device
        )

        # 5. 计算总损失（应用损失平衡系数，公式8）
        loss = loss_pred + igcan_config.loss["lambda1"] * loss_anomaly + igcan_config.loss["lambda2"] * loss_group

        # 6. 反向传播与参数更新
        loss.backward()  # 梯度计算
        optimizer.step()  # 参数更新

        # 7. 累计损失（用于计算平均）
        batch_size = X_i.shape[0]
        total_loss += loss.item() * batch_size
        total_pred_loss += loss_pred.item() * batch_size
        total_anomaly_loss += loss_anomaly.item() * batch_size
        total_group_loss += loss_group.item() * batch_size

        # 8. 更新进度条显示
        pbar.set_postfix({
            "total_loss": f"{loss.item():.4f}",
            "lpred": f"{loss_pred.item():.4f}",
            "lanomaly": f"{loss_anomaly.item():.4f}",
            "lgroup": f"{loss_group.item():.4f}"
        })

    # 计算平均损失（按样本数归一化）
    avg_loss = total_loss / len(train_loader.dataset)
    avg_pred_loss = total_pred_loss / len(train_loader.dataset)
    avg_anomaly_loss = total_anomaly_loss / len(train_loader.dataset)
    avg_group_loss = total_group_loss / len(train_loader.dataset)

    return {
        "train_total_loss": avg_loss,
        "train_pred_loss": avg_pred_loss,
        "train_anomaly_loss": avg_anomaly_loss,
        "train_group_loss": avg_group_loss
    }


def validate_one_epoch(
        model: IGCAN,
        val_loader: torch.utils.data.DataLoader,
        pred_loss_fn: TrajectoryPredLoss,
        anomaly_loss_fn: AnomalyDetectionLoss,
        group_loss_fn: GroupSimilarityLoss
) -> Dict[str, float]:
    """
    单轮验证：无梯度计算，评估模型在验证集上的损失与关键指标（AUC/ADE/FDE）
    返回：验证集指标（总损失、分项损失、AUC、ADE、FDE）
    """
    model.eval()  # 验证模式：关闭dropout
    total_loss = 0.0
    total_pred_loss = 0.0
    total_anomaly_loss = 0.0
    total_group_loss = 0.0
    device = igcan_config.training["device"]

    # 存储验证集预测结果（用于计算AUC/ADE/FDE）
    all_p_anomaly = []
    all_true_anomaly = []
    all_pred_future = []
    all_true_future = []

    with torch.no_grad():  # 关闭梯度计算，节省资源
        pbar = tqdm(val_loader, desc=f"[Val]")
        for batch_data in pbar:
            # 1. 提取批次数据
            X_i = batch_data["X_i"].to(device)
            group_trajs = batch_data["group_trajs"].to(device)
            anomaly_label = batch_data["anomaly_label"].to(device)
            future_traj = batch_data["future_traj"].to(device)

            # 2. 前向传播
            Fi, p_anomaly, pred_future, attn_weights = model(X_i, group_trajs, return_attn=True)

            # 3. 计算损失（逻辑与训练一致）
            loss_pred, _ = compute_pred_loss(
                F_i=Fi,
                true_traj_full=torch.cat([X_i, future_traj], dim=1),
                predictor=model.traj_predictor,
                pred_future=pred_future,  # 直接使用模型输出的预测未来轨迹，避免重复计算
                pred_loss_fn=pred_loss_fn
            )
            loss_anomaly, _ = compute_anomaly_loss(
                F_i=Fi,
                true_anomaly_label=anomaly_label,
                anomaly_predictor=model.anomaly_predictor,
                anomaly_logit=model.anomaly_predictor.get_logit(Fi),  # 直接获取logit，提升效率
                anomaly_loss_fn=anomaly_loss_fn,
                device=device
            )
            # Lgroup 简化计算（同训练逻辑）
            icao_i = "sample_icao"
            group_icaos = ["sample_icao"] * igcan_config.model["max_group_size"]
            loss_group, _, _ = compute_group_loss(
                icao_i=icao_i,
                group_icaos=group_icaos,
                preprocessed_df=pd.read_csv(igcan_config.data["preprocessed_data_path"], dtype={"icao号": str}),
                embedding_model=model.traj_embedding,
                cross_attn_model=model.cross_attn,
                Z_i=model.individual_perception(X_i),
                Z_g=model.group_perception(group_trajs),
                group_loss_fn=group_loss_fn,
                device=device
            )
            loss = loss_pred + igcan_config.loss["lambda1"] * loss_anomaly + igcan_config.loss["lambda2"] * loss_group

            # 4. 累计损失
            batch_size = X_i.shape[0]
            total_loss += loss.item() * batch_size
            total_pred_loss += loss_pred.item() * batch_size
            total_anomaly_loss += loss_anomaly.item() * batch_size
            total_group_loss += loss_group.item() * batch_size

            # 5. 收集预测结果（用于计算评估指标）
            all_p_anomaly.extend(p_anomaly.detach().cpu().numpy().flatten())
            all_true_anomaly.extend(anomaly_label.detach().cpu().numpy().flatten())
            all_pred_future.extend(pred_future.detach().cpu().numpy())
            all_true_future.extend(future_traj.detach().cpu().numpy())

            # 更新进度条
            pbar.set_postfix({"val_total_loss": f"{loss.item():.4f}"})

    # 6. 计算平均损失
    avg_loss = total_loss / len(val_loader.dataset)
    avg_pred_loss = total_pred_loss / len(val_loader.dataset)
    avg_anomaly_loss = total_anomaly_loss / len(val_loader.dataset)
    avg_group_loss = total_group_loss / len(val_loader.dataset)

    # 7. 计算关键评估指标（paper 4.3章节核心指标）
    # 7.1 异常检测AUC
    auc = compute_auc(all_true_anomaly, all_p_anomaly)
    # 7.2 轨迹预测误差（ADE/FDE）
    ade, fde = compute_ade(all_pred_future, all_true_future),compute_fde(all_pred_future, all_true_future)

    print(f"\n[Val] 平均总损失：{avg_loss:.4f} | AUC：{auc:.4f} | ADE：{ade:.4f} | FDE：{fde:.4f}")
    return {
        "val_total_loss": avg_loss,
        "val_pred_loss": avg_pred_loss,
        "val_anomaly_loss": avg_anomaly_loss,
        "val_group_loss": avg_group_loss,
        "val_auc": auc,
        "val_ade": ade,
        "val_fde": fde
    }


def save_model_checkpoint(
        model: IGCAN,
        optimizer: optim.Optimizer,
        epoch: int,
        val_auc: float,
        is_best: bool = False,
        checkpoint_dir: str = "../saved_models/"
) -> None:
    """
    保存模型Checkpoint，按论文4.2章节实验设置：
    - 每save_freq轮保存普通 checkpoint
    - 保存验证集AUC最优的模型（best_model.pth）
    """
    # 创建保存目录
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 构建Checkpoint内容
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_auc": val_auc,
        "config": igcan_config.get_config_dict()  # 保存参数配置，便于复现
    }

    # 保存普通Checkpoint（按save_freq）
    if (epoch + 1) % igcan_config.training["save_freq"] == 0:
        checkpoint_path = os.path.join(checkpoint_dir, f"igcan_epoch_{epoch + 1}.pth")
        torch.save(checkpoint, checkpoint_path)
        print(f"\n✅ 保存Checkpoint至：{checkpoint_path}")

    # 保存最优模型（基于验证集AUC）
    if is_best:
        best_path = os.path.join(checkpoint_dir, "igcan_best_model.pth")
        torch.save(checkpoint, best_path)
        print(f"✅ 保存最优模型至：{best_path}（当前AUC：{val_auc:.4f}）")


def train_igcan() -> None:
    """
    IGCAN模型完整训练流程：初始化→多轮训练/验证→早停→模型保存，严格匹配论文4.2章节实验设置
    """
    # 1. 初始化数据加载器
    train_loader, val_loader, test_loader = init_data_loaders()

    # 2. 初始化模型与优化器
    model, optimizer = init_model_optimizer()

    # 3. 初始化损失函数（参数来自config，与论文3.6章节一致）
    pred_loss_fn = TrajectoryPredLoss(loss_type=igcan_config.loss["loss_type_pred"])
    anomaly_loss_fn = AnomalyDetectionLoss(pos_weight=igcan_config.loss.get("pos_weight", 1.5))
    group_loss_fn = GroupSimilarityLoss()

    # 4. 训练监控变量（早停、最优模型）
    best_val_auc = 0.0  # 验证集最优AUC（论文4.3核心评估指标）
    early_stop_count = 0  # 早停计数器
    early_stop_patience = igcan_config.training["early_stop_patience"]

    # 5. 主训练循环（论文4.2设置100轮）
    print(f"\n开始IGCAN模型训练（共{igcan_config.training['epochs']}轮，早停耐心值={early_stop_patience}）")
    for epoch in range(igcan_config.training["epochs"]):
        # 5.1 单轮训练
        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            pred_loss_fn=pred_loss_fn,
            anomaly_loss_fn=anomaly_loss_fn,
            group_loss_fn=group_loss_fn,
            epoch=epoch
        )

        # 5.2 单轮验证
        val_metrics = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            pred_loss_fn=pred_loss_fn,
            anomaly_loss_fn=anomaly_loss_fn,
            group_loss_fn=group_loss_fn
        )

        # 5.3 模型保存
        current_val_auc = val_metrics["val_auc"]
        is_best = current_val_auc > best_val_auc
        if is_best:
            best_val_auc = current_val_auc
            early_stop_count = 0  # 最优性能更新，重置早停计数器
        else:
            early_stop_count += 1  # 无提升，累加早停计数器

        # 保存Checkpoint
        save_model_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            val_auc=current_val_auc,
            is_best=is_best
        )

        # 5.4 早停判断（论文4.2未明确，但工程常用以避免过拟合）
        if early_stop_count >= early_stop_patience:
            print(f"\n⚠️  早停触发：连续{early_stop_patience}轮验证集AUC无提升，停止训练")
            break

    # 6. 训练结束：在测试集上评估最优模型
    print(f"\n训练完成！加载最优模型在测试集上评估...")
    best_model_path = "../saved_models/igcan_best_model.pth"
    if os.path.exists(best_model_path):
        # 加载最优模型权重
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"✅ 加载最优模型（epoch {checkpoint['epoch'] + 1}，验证集AUC：{checkpoint['val_auc']:.4f}）")

        # 测试集评估
        test_metrics = validate_one_epoch(
            model=model,
            val_loader=test_loader,  # 复用验证逻辑，输入测试集加载器
            pred_loss_fn=pred_loss_fn,
            anomaly_loss_fn=anomaly_loss_fn,
            group_loss_fn=group_loss_fn
        )
        print(f"\n【测试集最终结果】（paper 4.3章节风格）")
        print(f"- 异常检测AUC：{test_metrics['val_auc']:.4f}（预期优于传统LSTM 15%+）")
        print(f"- 轨迹预测ADE：{test_metrics['val_ade']:.4f}（预期降低20%）")
        print(f"- 轨迹预测FDE：{test_metrics['val_fde']:.4f}（预期降低18%）")
    else:
        print(f"❌ 未找到最优模型文件：{best_model_path}，跳过测试集评估")


# --------------------------
# 主函数：启动IGCAN训练流程
# --------------------------
if __name__ == "__main__":
    # 打印训练配置（确认与论文一致）
    igcan_config.print_config()

    # 启动训练
    try:
        train_igcan()
    except Exception as e:
        print(f"\n❌ 训练过程出错：{str(e)}")
        raise