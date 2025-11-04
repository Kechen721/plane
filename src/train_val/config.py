import torch
from typing import Dict, List, Optional


# --------------------------
# 1. 全局参数配置类（按模块划分，便于管理与修改）
# 依据：
# - paper-architecter.pdf 4.2 章节：Transformer 结构、训练环境、群体设置
# - paper-architecter.pdf 3.6 章节：损失函数构成（λ1/λ2 为损失平衡系数）
# - presentation.pdf：输入轨迹维度、群体分组阈值
# --------------------------
class IGCANConfig:
    def __init__(self):
        # ====================== 模型核心参数（对应 paper 4.2 实验设置）======================
        self.model = {
            "transformer_layers": 6,  # Transformer 编码器层数：4.2 明确设置为6层
            "transformer_heads": 8,  # 注意力头数：4.2 明确设置为8头
            "transformer_hidden_dim": 512,  # 隐藏层维度：4.2 明确设置为512
            "input_feature_dim": 5,  # 输入特征维度：4.1 定义5维轨迹特征（纬度/经度/气压高度/速度/航向）
            "pos_encoding_max_len": 10000,  # 位置编码最大长度：覆盖民航典型飞行时间（≈3小时=10800秒）
            "dropout_rate": 0.1,  # Dropout 正则化：论文隐含抗过拟合设置，参考 Transformer 常用值
            "similarity_thresh": 0.7,  # 群体分组阈值θ：4.2 明确设置为0.7
            "max_group_size": 1000000  # 最大群体大小：4.2 限制为Top10相似轨迹
        }

        # ====================== 训练参数（对应 paper 4.2 实验设置）======================
        self.training = {
            "optimizer": "Adam",  # 优化器：4.2 明确使用Adam
            "learning_rate": 0.001,  # 学习率：4.2 明确设置为0.001
            "epochs": 100,  # 训练轮次：4.2 明确设置为100轮
            "batch_size": 32,  # 批次大小：4.2 明确设置为32
            "val_ratio": 0.2,  # 验证集比例：论文未明确，默认0.2（合理划分训练/验证）
            "test_ratio": 0.2,  # 测试集比例：论文未明确，默认0.2
            "shuffle": True,  # 训练集打乱：4.2 实验隐含训练逻辑
            "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),  # 设备：4.2 要求NVIDIA GPU
            "save_freq": 10,  # 模型保存频率：每10轮保存一次 checkpoint
            "early_stop_patience": 15  # 早停耐心值：避免过拟合，验证集性能15轮无提升则停止
        }

        # ====================== 损失函数参数（对应 paper 3.6 损失公式）======================
        self.loss = {
            "lambda1": 1.0,  # L_anomaly 平衡系数：论文未明确，默认1.0（可根据实验调优）
            "lambda2": 0.5,  # L_group 平衡系数：论文未明确，默认0.5（群体正则化权重略低）
            "loss_type_pred": "smooth_l1",  # L_pred 损失类型：3.6 隐含支持，默认抗异常值的smooth_l1
            "smooth_l1_beta": 1.0,  # Smooth L1 平衡参数：PyTorch标准值，与论文兼容
            "pred_window_ratio": 0.3  # L_pred 预测窗口：用前70%历史预测后30%未来，与 dataset.py 一致
        }

        # ====================== 数据参数（与 dataset.py、similarity_grouping.py 兼容）======================
        self.data = {
            "traj_feature_cols": ["纬度", "经度", "气压高度", "速度", "航向"],  # 5维特征：4.1 定义
            "label_col": "anomaly_label",  # 异常标签列名：与 dataset.py 一致
            "raw_data_path": "data/raw/raw_adsb_data.csv",  # 原始数据路径
            "preprocessed_data_path": "data/preprocessed/igcan_preprocessed_traj.csv",  # 预处理数据路径
            "group_result_path": "data/preprocessed/igcan_groups.csv",  # 群体分组结果路径
            "label_path": "data/preprocessed/igcan_anomaly_labels.csv",  # 异常标签路径
            "split_data_path": "data/splits/"  # 划分后的训练/验证/测试集保存路径
        }

    def get_config_dict(self) -> Dict[str, Dict]:
        """将配置转换为字典，便于后续模块调用（如 train.py、model/igcan.py）"""
        return {
            "model": self.model,
            "training": self.training,
            "loss": self.loss,
            "data": self.data
        }

    def print_config(self) -> None:
        """打印完整配置信息，便于验证与调试（对应论文设置标注）"""
        print("=" * 80)
        print("IGCAN 模型与训练配置（严格基于 paper-architecter.pdf）")
        print("=" * 80)

        # 打印模型参数
        print("\n【1. 模型参数】（paper 4.2 实验设置）")
        for k, v in self.model.items():
            if k == "similarity_thresh":
                print(f"  {k}: {v} → 群体分组阈值θ（paper 3.3/4.2）")
            elif k in ["transformer_layers", "transformer_heads", "transformer_hidden_dim"]:
                print(f"  {k}: {v} → Transformer 结构参数（paper 4.2）")
            else:
                print(f"  {k}: {v}")

        # 打印训练参数
        print("\n【2. 训练参数】（paper 4.2 实验设置）")
        for k, v in self.training.items():
            if k == "optimizer" or k == "learning_rate" or k == "epochs" or k == "batch_size":
                print(f"  {k}: {v} → 核心训练参数（paper 4.2）")
            elif k == "device":
                print(f"  {k}: {v} → 计算设备（paper 4.2 要求GPU）")
            else:
                print(f"  {k}: {v}")

        # 打印损失参数
        print("\n【3. 损失函数参数】（paper 3.6 损失公式）")
        for k, v in self.loss.items():
            if k in ["lambda1", "lambda2"]:
                print(f"  {k}: {v} → 损失平衡系数（paper 3.6 公式8，可实验调优）")
            elif k == "loss_type_pred":
                print(f"  {k}: {v} → L_pred 损失类型（paper 3.6 隐含支持）")
            else:
                print(f"  {k}: {v}")

        # 打印数据参数
        print("\n【4. 数据参数】（paper 4.1 数据集定义）")
        for k, v in self.data.items():
            if k == "traj_feature_cols":
                print(f"  {k}: {v} → 5维轨迹特征（paper 4.1）")
            else:
                print(f"  {k}: {v}")
        print("=" * 80)


# --------------------------
# 2. 全局配置实例（供其他模块直接导入使用，确保全项目参数统一）
# --------------------------
# 创建配置实例，其他模块可通过 `from src.train_val.config import igcan_config` 导入
igcan_config = IGCANConfig()

# --------------------------
# 3. 主函数：验证配置加载与打印（确保参数与论文一致）
# --------------------------
if __name__ == "__main__":
    # 打印完整配置
    igcan_config.print_config()

    # 验证关键参数与论文的一致性
    critical_params_check = [
        ("Transformer层数", igcan_config.model["transformer_layers"], 6),
        ("Transformer头数", igcan_config.model["transformer_heads"], 8),
        ("Transformer隐藏维度", igcan_config.model["transformer_hidden_dim"], 512),
        ("学习率", igcan_config.training["learning_rate"], 0.001),
        ("批次大小", igcan_config.training["batch_size"], 32),
        ("训练轮次", igcan_config.training["epochs"], 100),
        ("群体分组阈值θ", igcan_config.model["similarity_thresh"], 0.7),
        ("最大群体大小", igcan_config.model["max_group_size"], 10)
    ]

    print("\n【关键参数一致性验证】（与 paper 4.2 对比）")
    all_match = True
    for param_name, config_val, paper_val in critical_params_check:
        if config_val == paper_val:
            print(f"  ✅ {param_name}: 配置值={config_val}，与论文一致")
        else:
            print(f"  ❌ {param_name}: 配置值={config_val}，论文值={paper_val}（需修正）")
            all_match = False

    if all_match:
        print("\n✅ 所有关键参数与 paper-architecter.pdf 实验设置一致，可直接用于模型训练！")
    else:
        print("\n❌ 部分参数与论文不一致，请根据提示修正后再使用！")