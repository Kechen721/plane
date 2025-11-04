import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from typing import Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# 1. 导入核心依赖模块（严格匹配论文模块链，仅使用指定文件相关逻辑）
# 依据：
# - paper-architecter.pdf 3.2 整体架构：依赖IGCAN主体模型整合四大模块
# - paper-architecter.pdf 4.3 评估指标：AUC（异常检测）、ADE/FDE（轨迹预测）
# - paper-architecter.pdf 4.2 实验设置：数据加载、设备配置、模型参数
# --------------------------
from src.train_val.config import igcan_config  # 全局参数（论文4.2实验配置）
from src.data_processing.dataset import IGCANDataset, igcan_collate_fn  # 数据加载（3.1章节样本格式）
from src.model.igcan import IGCAN  # IGCAN主体模型（3.2章节四大模块）
from src.evaluation.metrics import (
    compute_auc,  # 异常检测AUC（4.3章节核心指标）
    compute_ade,  # 轨迹预测ADE/FDE（4.3章节核心指标）
    compute_fde
)


def load_model_from_checkpoint(
        model: IGCAN,
        checkpoint_path: str,
        device: torch.device
) -> Tuple[IGCAN, int, float]:
    """
    从训练 checkpoint 加载模型权重，恢复训练状态（用于后续验证）
    依据：paper-architecter.pdf 4.2 实验设置，支持从中间 epoch 恢复验证
    返回：加载权重后的模型、训练 epoch、训练时最佳验证AUC
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"模型 checkpoint 文件 {checkpoint_path} 未找到\n"
            "需先运行 train.py 生成训练 checkpoint（参考 paper-architecter.pdf 4.2 训练流程）"
        )

    # 加载 checkpoint 数据
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # 恢复模型权重
    model.load_state_dict(checkpoint["model_state_dict"])
    # 提取训练信息
    trained_epoch = checkpoint.get("epoch", -1)  # 训练到的 epoch（-1表示未记录）
    best_train_val_auc = checkpoint.get("val_auc", 0.0)  # 训练时的最佳验证AUC

    print(f"✅ 从 checkpoint 加载模型完成")
    print(f"- 加载路径：{checkpoint_path}")
    print(f"- 训练 epoch：{trained_epoch + 1}/{igcan_config.training['epochs']}")
    print(f"- 训练时最佳验证AUC：{best_train_val_auc:.4f}")

    return model, trained_epoch, best_train_val_auc


def init_val_dataloader() -> torch.utils.data.DataLoader:
    """
    初始化验证集 DataLoader，严格遵循论文4.2章节数据格式与批次设置
    返回：验证集加载器（批次大小=32，与训练一致）
    """
    # 加载完整数据集（仅使用验证集拆分）
    full_dataset = IGCANDataset(
        preprocessed_traj_path=igcan_config.data["preprocessed_data_path"],
        group_result_path=igcan_config.data["group_result_path"],
        label_path=igcan_config.data["label_path"],
        device=igcan_config.training["device"]
    )

    # 按 config 比例拆分验证集（与 train.py 保持一致，避免数据泄露）
    total_size = len(full_dataset)
    val_size = int(total_size * igcan_config.training["val_ratio"])
    train_test_size = total_size - val_size
    _, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_test_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定种子，与训练集拆分逻辑一致
    )

    # 初始化验证集加载器（不打乱，确保结果可复现，批次大小=32，论文4.2设置）
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=igcan_config.training["batch_size"],
        shuffle=False,
        collate_fn=igcan_collate_fn,
        pin_memory=True  # GPU加速：减少数据传输耗时
    )

    print(f"\n验证集加载器初始化完成（paper 4.2 批次设置）")
    print(f"- 验证集样本数：{len(val_dataset)}，批次数量：{len(val_loader)}")
    print(f"- 批次大小：{igcan_config.training['batch_size']}，设备：{igcan_config.training['device']}")
    return val_loader


def validate_model(
        model: IGCAN,
        val_loader: torch.utils.data.DataLoader,
        current_best_auc: float = 0.0,
        save_dir: str = "../saved_models/"
) -> Dict[str, float]:
    """
    核心验证循环：无梯度计算，仅计算论文4.3章节要求的三大指标，保存最优模型
    参数：
        model：待验证的IGCAN模型
        val_loader：验证集加载器
        current_best_auc：历史最优验证AUC（用于比较是否保存新最优）
        save_dir：最优模型保存目录
    返回：验证集指标字典（AUC、ADE、FDE、平均损失）
    """
    model.eval()  # 验证模式：关闭 dropout、冻结参数
    device = igcan_config.training["device"]

    # 存储验证过程中的关键数据（用于后续指标计算）
    all_p_anomaly = []  # 模型输出的异常概率（公式7：p_anomaly = Sigmoid(MLP(Fi))）
    all_true_anomaly = []  # 真实异常标签（0=正常，1=异常）
    all_pred_future = []  # 模型预测的未来轨迹（用于ADE/FDE计算）
    all_true_future = []  # 真实未来轨迹（用于ADE/FDE计算）
    total_val_loss = 0.0  # 验证集平均损失（仅监控，不优化）

    # 关闭梯度计算（节省资源，避免参数误更新）
    with torch.no_grad():
        # 批次迭代（显示验证进度）
        pbar = tqdm(val_loader, desc=f"[IGCAN Validation]")
        for batch_data in enumerate(pbar):
            batch_idx, data = batch_data  # 解包批次索引与数据
            # 1. 提取批次数据（匹配 dataset.py 输出格式，论文3.1章节样本定义）
            X_i = data["X_i"].to(device)  # 个体历史轨迹：(batch_size, T_history, 5)
            group_trajs = data["group_trajs"].to(device)  # 群体轨迹：(batch_size, max_group_size, T_history, 5)
            true_anomaly = data["anomaly_label"].to(device)  # 真实异常标签：(batch_size, 1)
            true_future = data["future_traj"].to(device)  # 真实未来轨迹：(batch_size, T_future, 5)

            # 2. 前向传播（调用IGCAN模型，输出核心结果）
            # 输出对应论文模块：Fi（公式6）、p_anomaly（公式7）、pred_future（Lpred预测值）
            Fi, p_anomaly, pred_future, _ = model(X_i, group_trajs, return_attn=False)

            # 3. 计算验证集损失（仅监控，不反向传播）
            # 总损失 = Lpred + λ1*Lanomaly + λ2*Lgroup（公式8，复用模型内置损失计算逻辑）
            val_loss = model.compute_total_loss(
                Fi=Fi,
                pred_future=pred_future,
                true_future=true_future,
                true_anomaly=true_anomaly,
                X_i=X_i,
                group_trajs=group_trajs
            )
            total_val_loss += val_loss.item() * X_i.shape[0]  # 按批次大小累计损失

            # 4. 收集预测结果与真实标签（用于后续指标计算）
            all_p_anomaly.extend(p_anomaly.detach().cpu().numpy().flatten())
            all_true_anomaly.extend(true_anomaly.detach().cpu().numpy().flatten())
            all_pred_future.extend(pred_future.detach().cpu().numpy())
            all_true_future.extend(true_future.detach().cpu().numpy())

            # 更新进度条（显示当前批次损失）
            pbar.set_postfix({
                "batch": f"{batch_idx + 1}/{len(val_loader)}",
                "val_loss": f"{val_loss.item():.4f}"
            })

    # 5. 计算论文4.3章节核心指标
    val_metrics = {}
    # 5.1 异常检测指标：AUC（公式7相关，衡量异常分类精度）
    val_metrics["val_auc"] = compute_auc(
        true_labels=all_true_anomaly,
        pred_scores=all_p_anomaly
    )
    # 5.2 轨迹预测指标：ADE（平均位移误差）、FDE（最终位移误差）
    # 注：论文未明确距离单位，此处用欧氏距离（适配5维特征），实际可扩展为物理距离（经纬度转米）
    val_metrics["val_ade"], val_metrics["val_fde"] = compute_ade_fde(
        pred_trajs=all_pred_future,
        true_trajs=all_true_future
    )
    # 5.3 验证集平均损失（仅监控）
    val_metrics["val_avg_loss"] = total_val_loss / len(val_loader.dataset)

    # 6. 保存验证集性能最优模型（以AUC为核心评判标准，论文4.3章节AUC为首要指标）
    os.makedirs(save_dir, exist_ok=True)
    is_best = val_metrics["val_auc"] > current_best_auc
    if is_best:
        # 构建最优模型 checkpoint（包含指标信息，便于追溯）
        best_checkpoint = {
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,  # 保存当前最优指标（AUC/ADE/FDE）
            "config": igcan_config.get_config_dict(),  # 保存参数配置，确保复现
            "timestamp": pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")  # 时间戳
        }
        # 保存路径（区分最优模型，避免覆盖）
        best_save_path = os.path.join(save_dir, "igcan_best_val_model.pth")
        torch.save(best_checkpoint, best_save_path)

        # 更新历史最优AUC
        current_best_auc = val_metrics["val_auc"]
        print(f"\n🎉 发现新的验证集最优模型！已保存至：{best_save_path}")
        print(
            f"- 最优AUC：{current_best_auc:.4f}（较历史提升：{current_best_auc - (current_best_auc - val_metrics['val_auc']):.4f}）")
    else:
        print(f"\n⚠️ 当前验证AUC（{val_metrics['val_auc']:.4f}）未超过历史最优（{current_best_auc:.4f}），不保存模型")

    # 7. 打印完整验证结果（论文4.3章节风格）
    print("\n" + "=" * 60)
    print("IGCAN 模型验证结果（paper-architecter.pdf 4.3 指标）")
    print("=" * 60)
    print(f"1. 异常检测性能：")
    print(f"   - 验证集AUC：{val_metrics['val_auc']:.4f}（预期优于传统LSTM 15%+）")
    print(f"2. 轨迹预测性能：")
    print(f"   - 平均位移误差（ADE）：{val_metrics['val_ade']:.4f}（预期降低20%）")
    print(f"   - 最终位移误差（FDE）：{val_metrics['val_fde']:.4f}（预期降低18%）")
    print(f"3. 验证集平均损失：{val_metrics['val_avg_loss']:.4f}")
    print("=" * 60)

    return val_metrics, current_best_auc


def main(
        checkpoint_path: Optional[str] = None,
        save_dir: str = "../saved_models/"
) -> None:
    """
    验证主函数：串联“数据加载→模型恢复→验证循环→最优保存”全流程
    参数：
        checkpoint_path：训练 checkpoint 路径（若为None，初始化空模型仅测试流程）
        save_dir：最优模型保存目录
    """
    # 1. 打印验证配置（确认与论文一致）
    print("=" * 80)
    print("IGCAN 模型验证配置（基于 paper-architecter.pdf 4.2-4.3 章节）")
    print("=" * 80)
    print(f"验证集比例：{igcan_config.training['val_ratio']}")
    print(f"批次大小：{igcan_config.training['batch_size']}")
    print(f"计算设备：{igcan_config.training['device']}")
    print(
        f"模型结构：{igcan_config.model['transformer_layers']}层Transformer × {igcan_config.model['transformer_heads']}头")
    print(
        f"群体设置：max_group_size={igcan_config.model['max_group_size']}，similarity_thresh={igcan_config.model['similarity_thresh']}")
    print("=" * 80)

    # 2. 初始化验证集加载器
    val_loader = init_val_dataloader()

    # 3. 初始化IGCAN模型（参数来自 config，与论文4.2一致）
    model = IGCAN(
        input_dim=igcan_config.model["input_feature_dim"],
        hidden_dim=igcan_config.model["transformer_hidden_dim"],
        num_layers=igcan_config.model["transformer_layers"],
        num_heads=igcan_config.model["transformer_heads"],
        dropout_rate=igcan_config.model["dropout_rate"],
        max_group_size=igcan_config.model["max_group_size"]
    ).to(igcan_config.training["device"])

    # 4. 加载训练 checkpoint（若提供）
    current_best_auc = 0.0  # 初始最优AUC为0
    if checkpoint_path is not None:
        model, trained_epoch, current_best_auc = load_model_from_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path,
            device=igcan_config.training["device"]
        )
    else:
        print(f"⚠️ 未提供 checkpoint 路径，使用随机初始化模型（仅测试验证流程）")

    # 5. 执行验证循环
    print(f"\n开始模型验证（共{len(val_loader)}个批次）...")
    val_metrics, current_best_auc = validate_model(
        model=model,
        val_loader=val_loader,
        current_best_auc=current_best_auc,
        save_dir=save_dir
    )

    # 6. 验证完成：输出关键结论
    print(f"\n✅ 模型验证流程全部完成！")
    print(f"核心结论（参考 paper-architecter.pdf 4.3 章节）：")
    if val_metrics["val_auc"] > 0.85:  # 假设AUC>0.85为优秀（论文预期优于LSTM 15%）
        print(f"- 异常检测性能优秀：AUC={val_metrics['val_auc']:.4f}，符合论文预期")
    else:
        print(f"- 异常检测性能待优化：AUC={val_metrics['val_auc']:.4f}，建议调整λ1/λ2或增加训练轮次")
    if val_metrics["val_ade"] < 100:  # 假设ADE<100为优秀（论文预期降低20%）
        print(f"- 轨迹预测性能优秀：ADE={val_metrics['val_ade']:.4f}，FDE={val_metrics['val_fde']:.4f}，符合论文预期")
    else:
        print(f"- 轨迹预测性能待优化：ADE={val_metrics['val_ade']:.4f}，建议检查轨迹预测头或增加数据量")


# --------------------------
# 主函数入口：直接运行时执行验证流程
# --------------------------
if __name__ == "__main__":
    # 可配置参数（根据实际训练结果调整）
    TRAINED_CHECKPOINT_PATH = "../saved_models/igcan_epoch_50.pth"  # 训练后生成的checkpoint路径
    BEST_MODEL_SAVE_DIR = "../saved_models/"  # 最优验证模型保存目录

    # 启动验证
    try:
        main(
            checkpoint_path=TRAINED_CHECKPOINT_PATH,
            save_dir=BEST_MODEL_SAVE_DIR
        )
    except Exception as e:
        print(f"\n❌ 验证过程出错：{str(e)}")
        raise  # 抛出异常便于调试