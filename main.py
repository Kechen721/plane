import argparse
import os
import torch
import pandas as pd
import numpy as np
from typing import Optional

# --------------------------
# 1. 导入项目核心模块（复用此前所有代码模块，确保流程连贯）
# 依据：所有模块参数从 config.py 统一读取，避免硬编码，与论文4.2实验设置一致
# --------------------------
from src.train_val.config import igcan_config  # 全局参数（模型/训练/数据配置）
from src.data_processing.dataset import IGCANDataset, igcan_collate_fn  # 数据加载
from src.model.igcan import IGCAN  # IGCAN主体模型
from src.train_val.train import train_igcan  # 训练流程
from src.train_val.val import main as val_main  # 验证流程（复用val.py主函数）
from src.interface.infer import main as infer_main  # 推理流程（复用infer.py主函数）
from src.interface.visualize import (  # 可视化流程
    prepare_visual_data,
    compute_anomaly_points,
    plot_anomaly_summary
)
from src.evaluation.ablation import run_ablation_experiment  # 消融实验
from src.evaluation.baseline_comparison import run_baseline_comparison  # 基线对比
from src.evaluation.metrics import compute_auc, compute_ade, compute_fde  # 指标计算


# --------------------------
# 2. 定义核心功能函数（对应项目关键流程，复用已有模块逻辑）
# --------------------------
def run_training() -> None:
    """执行模型训练流程（调用 train.py 核心逻辑，自动处理数据加载与模型保存）"""
    print("=" * 80)
    print("IGCAN 模型训练流程（对应 paper-architecter.pdf 4.2 章节实验设置）")
    print("=" * 80)
    # 直接调用 train.py 的核心训练函数，复用训练逻辑
    train_igcan()
    print("\n✅ 训练流程完成！最优模型已保存至：../saved_models/")


def run_validation(model_path: str) -> None:
    """执行模型验证流程（调用 val.py 逻辑，加载指定模型评估验证集性能）"""
    print("=" * 80)
    print(f"IGCAN 模型验证流程（加载模型：{os.path.basename(model_path)}）")
    print("=" * 80)
    # 调用 val.py 的主函数，传入模型路径
    val_main(checkpoint_path=model_path)
    print("\n✅ 验证流程完成！验证结果已打印，指标包含AUC/ADE/FDE（paper-architecter.pdf 4.3章节）")


def run_inference(new_traj_path: str, model_path: str) -> None:
    """执行推理流程（调用 infer.py 逻辑，对新轨迹输出异常概率与未来轨迹）"""
    print("=" * 80)
    print(f"IGCAN 模型推理流程（新轨迹：{os.path.basename(new_traj_path)}）")
    print("=" * 80)
    # 调用 infer.py 的主函数，传入新轨迹路径与模型路径
    infer_main(new_traj_path=new_traj_path, best_model_path=model_path)
    print("\n✅ 推理流程完成！异常概率与未来轨迹预测结果已打印")


def run_visualization(
        individual_traj_path: str,
        group_trajs_path: str,
        pred_traj_path: str,
        model_path: str,
        save_path: str
) -> None:
    """执行结果可视化（调用 visualize.py 逻辑，生成多维度对比图）"""
    print("=" * 80)
    print("IGCAN 结果可视化流程（对应 paper-architecter.pdf 4.3 章节可视化需求）")
    print("=" * 80)

    # 1. 加载数据（此处假设数据为CSV格式，含5维特征+相对时间）
    def load_traj_from_csv(path: str) -> np.ndarray:
        """从CSV加载轨迹数据，提取5维特征"""
        df = pd.read_csv(path)
        return df[igcan_config.data["traj_feature_cols"]].values

    individual_traj = load_traj_from_csv(individual_traj_path)
    group_trajs = [load_traj_from_csv(os.path.join(group_trajs_path, f)) for f in os.listdir(group_trajs_path) if
                   f.endswith(".csv")]
    pred_traj = load_traj_from_csv(pred_traj_path)

    # 2. 准备可视化数据（复用 visualize.py 函数）
    visual_data = prepare_visual_data(
        individual_traj=individual_traj,
        group_trajs=group_trajs,
        pred_traj=pred_traj,
        time_steps=np.arange(len(individual_traj) + len(pred_traj))
    )

    # 3. 计算异常点（基于高度特征，paper-4.3章节高度偏差场景）
    anomaly_mask = compute_anomaly_points(visual_data, feature_idx=2)

    # 4. 加载模型获取异常概率（复用 infer.py 逻辑）
    from src.interface.infer import load_best_model, infer_new_traj
    model, device = load_best_model(checkpoint_path=model_path)
    new_traj_df = pd.read_csv(individual_traj_path)
    infer_result = infer_new_traj(model=model, new_traj_df=new_traj_df, device=device)

    # 5. 生成异常总结可视化图（复用 visualize.py 函数）
    plot_anomaly_summary(
        visual_data=visual_data,
        anomaly_mask=anomaly_mask,
        anomaly_prob=infer_result["anomaly_probability"],
        is_anomaly=infer_result["is_anomaly"],
        save_path=save_path
    )
    print(f"\n✅ 可视化流程完成！图表已保存至：{save_path}")


def run_ablation(model_type: str) -> None:
    """执行消融实验（调用 ablation.py 逻辑，验证指定消融模型性能）"""
    print("=" * 80)
    print(f"IGCAN 消融实验流程（模型类型：{model_type}）")
    print("=" * 80)
    # 调用 ablation.py 函数，支持 full/no_group/no_cross_attn/no_group_loss
    result = run_ablation_experiment(ablation_type=model_type, save_results=True)
    print(f"\n✅ 消融实验完成！结果已保存至：../results/ablation/ablation_results.csv")
    print(f"核心指标：AUC={result['val_auc']:.4f}，ADE={result['val_ade']:.4f}，FDE={result['val_fde']:.4f}")


def run_baseline() -> None:
    """执行基线对比（调用 baseline_comparison.py 逻辑，对比IGCAN与基线模型）"""
    print("=" * 80)
    print("IGCAN 基线对比实验流程（对应 paper-architecter.pdf 4.3 章节）")
    print("=" * 80)
    # 调用 baseline_comparison.py 函数，对比 LSTM/纯Transformer/IGCAN
    result_df = run_baseline_comparison(model_types=["lstm_baseline", "transformer_individual", "igcan"])
    print(f"\n✅ 基线对比完成！结果已保存至：../results/baseline/baseline_comparison.csv")
    print(
        f"IGCAN 性能优势：AUC较LSTM提升 {result_df[result_df['model_type'] == 'igcan']['auc_improvement'].iloc[0]:.2f}%（预期≥15%）")


# --------------------------
# 3. 命令行参数解析（提供用户友好的功能选择接口）
# --------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IGCAN 项目主入口（Individual-Group Cross-Perception Attention Network）")
    # 核心功能选择（必选）
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "val", "infer", "visualize", "ablation", "baseline"],
        help="功能模式：\n"
             "  train: 训练IGCAN模型（默认使用config参数）\n"
             "  val: 验证训练好的模型（需指定--model_path）\n"
             "  infer: 对新轨迹推理（需指定--data_path和--model_path）\n"
             "  visualize: 生成结果可视化图（需指定多个数据路径）\n"
             "  ablation: 执行消融实验（需指定--ablation_type）\n"
             "  baseline: 执行基线对比实验（对比LSTM/纯Transformer/IGCAN）"
    )

    # 通用参数（模型路径）
    parser.add_argument(
        "--model_path",
        type=str,
        default="../saved_models/igcan_best_val_model.pth",
        help="模型文件路径（默认：训练生成的最优模型）"
    )

    # 推理/可视化数据路径
    parser.add_argument(
        "--data_path",
        type=str,
        default="../data/infer/new_traj.csv",
        help="新轨迹数据路径（mode=infer时使用，默认：示例新轨迹）"
    )
    parser.add_argument(
        "--individual_traj_path",
        type=str,
        default="../data/visualize/individual_traj.csv",
        help="个体轨迹路径（mode=visualize时使用）"
    )
    parser.add_argument(
        "--group_trajs_path",
        type=str,
        default="../data/visualize/group_trajs/",
        help="群体轨迹文件夹路径（mode=visualize时使用，含多个CSV）"
    )
    parser.add_argument(
        "--pred_traj_path",
        type=str,
        default="../data/visualize/pred_traj.csv",
        help="预测轨迹路径（mode=visualize时使用）"
    )
    parser.add_argument(
        "--save_vis_path",
        type=str,
        default="../results/visualization/main_anomaly_summary.png",
        help="可视化图表保存路径（mode=visualize时使用）"
    )

    # 消融实验参数
    parser.add_argument(
        "--ablation_type",
        type=str,
        default="no_cross_attn",
        choices=["full", "no_group", "no_cross_attn", "no_group_loss"],
        help="消融模型类型（mode=ablation时使用，默认：无交叉注意力）"
    )

    return parser.parse_args()


# --------------------------
# 4. 主函数（根据命令行参数执行对应功能）
# --------------------------
def main():
    args = parse_args()
    # 打印项目信息与配置
    print("=" * 80)
    print("Individual-Group Cross-Perception Attention Network (IGCAN)")
    print("基于 paper-architecter.pdf 实现，项目主入口")
    print("=" * 80)
    print(f"当前功能模式：{args.mode}")
    print(f"使用设备：{igcan_config.training['device']}（优先GPU，符合论文4.2章节）")
    print(
        f"模型参数：{igcan_config.model['transformer_layers']}层Transformer × {igcan_config.model['transformer_heads']}头，隐藏维度={igcan_config.model['transformer_hidden_dim']}")
    print("=" * 80)

    # 根据模式执行对应功能
    try:
        if args.mode == "train":
            run_training()

        elif args.mode == "val":
            # 验证模型路径存在
            if not os.path.exists(args.model_path):
                raise FileNotFoundError(f"模型文件不存在：{args.model_path}")
            run_validation(model_path=args.model_path)

        elif args.mode == "infer":
            # 验证新轨迹路径存在
            if not os.path.exists(args.data_path):
                raise FileNotFoundError(f"新轨迹文件不存在：{args.data_path}")
            run_inference(new_traj_path=args.data_path, model_path=args.model_path)

        elif args.mode == "visualize":
            # 验证可视化所需数据路径存在
            vis_paths = [args.individual_traj_path, args.group_trajs_path, args.pred_traj_path]
            for path in vis_paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"可视化数据路径不存在：{path}")
            run_visualization(
                individual_traj_path=args.individual_traj_path,
                group_trajs_path=args.group_trajs_path,
                pred_traj_path=args.pred_traj_path,
                model_path=args.model_path,
                save_path=args.save_vis_path
            )

        elif args.mode == "ablation":
            run_ablation(model_type=args.ablation_type)

        elif args.mode == "baseline":
            run_baseline()

        print("\n" + "=" * 80)
        print("IGCAN 项目功能执行完成！")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ 功能执行出错：{str(e)}")
        print("请检查参数配置或数据路径后重试！")
        raise


if __name__ == "__main__":
    main()