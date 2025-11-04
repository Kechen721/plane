import os

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
from typing import List, Optional, Dict
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# 1. 全局配置（匹配论文可视化风格，确保图表清晰可辨）
# 依据：paper-architecter.pdf 4.3 章节结果呈现，需区分不同轨迹类型、突出异常点
# --------------------------
VIS_CONFIG = {
    "figure_size": (15, 10),  # 图表大小（适配论文插图）
    "dpi": 300,  # 图片分辨率（高清，符合投稿要求）
    "colors": {
        "individual": "#1f77b4",  # 个体轨迹：蓝色（主轨迹）
        "group_avg": "#2ca02c",  # 群体平均轨迹：绿色（基准）
        "predicted": "#ff7f0e",  # 预测轨迹：橙色（未来预测）
        "true_future": "#d62728",  # 真实未来轨迹：红色（对比基准）
        "anomaly_point": "#9467bd"  # 异常偏离点：紫色（突出标注）
    },
    "line_styles": {
        "individual": "-",  # 个体轨迹：实线
        "group_avg": "--",  # 群体平均轨迹：虚线（区分基准）
        "predicted": "-.",  # 预测轨迹：点划线（未来标识）
        "true_future": "-"  # 真实未来轨迹：实线（对比用）
    },
    "line_width": 2.0,  # 线条宽度（清晰可见）
    "anomaly_threshold": 1.5,  # 异常偏离阈值：1.5倍群体标准差（统计意义上的异常）
    "feature_labels": {  # 特征列名（对应4.1章节5维特征）
        "latitude": "纬度",
        "longitude": "经度",
        "altitude": "气压高度（m）",
        "speed": "速度（km/h）",
        "heading": "航向（°）",
        "time": "相对时间（s）"
    },
    "save_format": "png"  # 保存格式（支持png/pdf）
}

# 设置中文字体（避免乱码，适配中文论文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def prepare_visual_data(
        individual_traj: np.ndarray or pd.DataFrame,
        group_trajs: np.ndarray or List[np.ndarray],
        pred_traj: np.ndarray,
        true_future_traj: Optional[np.ndarray] = None,
        time_steps: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """
    准备可视化数据：统一格式、计算群体平均轨迹、对齐时间步
    依据：
    - paper-architecter.pdf 3.5 章节：群体平均轨迹基于 Zg 映射（此处用原始群体轨迹平均，或通过轨迹预测头映射编码特征）
    - paper-architecter.pdf 4.1 章节：5维轨迹特征（纬度/经度/高度/速度/航向）
    参数：
        individual_traj：个体轨迹数据，shape=(T_history, 5) 或 DataFrame（含5维特征）
        group_trajs：群体内所有轨迹，shape=(N, T_history, 5) 或 List[(T_history,5)]（N=群体大小）
        pred_traj：预测未来轨迹，shape=(T_future, 5)
        true_future_traj：真实未来轨迹（可选），shape=(T_future, 5)
        time_steps：相对时间步（可选），shape=(T_history + T_future,)
    返回：
        visual_data：可视化数据字典，含个体/群体平均/预测/真实未来轨迹、时间步
    """
    # 1. 统一数据格式为 numpy 数组（5维特征顺序：纬度[0], 经度[1], 高度[2], 速度[3], 航向[4]）
    if isinstance(individual_traj, pd.DataFrame):
        individual_traj = individual_traj[VIS_CONFIG["feature_labels"].keys()].values[:, :5]
    individual_traj = np.array(individual_traj, dtype=np.float32)

    if isinstance(group_trajs, List):
        group_trajs = np.stack(group_trajs, axis=0)
    group_trajs = np.array(group_trajs, dtype=np.float32)

    pred_traj = np.array(pred_traj, dtype=np.float32)
    true_future_traj = np.array(true_future_traj, dtype=np.float32) if true_future_traj is not None else None

    # 2. 计算群体平均轨迹（对应 3.5 章节 Zg 映射后的群体模式，此处为原始轨迹平均，简化实现）
    group_avg_traj = np.mean(group_trajs, axis=0)  # shape=(T_history, 5)
    # 计算群体轨迹的标准差（用于异常阈值判断）
    group_traj_std = np.std(group_trajs, axis=0)  # shape=(T_history, 5)

    # 3. 对齐时间步（历史时间步 + 未来时间步）
    T_history = individual_traj.shape[0]
    T_future = pred_traj.shape[0] if pred_traj is not None else 0
    if time_steps is None:
        time_steps = np.arange(T_history + T_future)  # 默认时间步：0,1,2,...

    # 4. 整合数据（区分历史与未来部分）
    visual_data = {
        "individual": individual_traj,  # 个体历史轨迹：(T_history,5)
        "group_avg": group_avg_traj,  # 群体平均历史轨迹：(T_history,5)
        "group_std": group_traj_std,  # 群体轨迹标准差：(T_history,5)
        "predicted": pred_traj,  # 预测未来轨迹：(T_future,5)
        "true_future": true_future_traj,  # 真实未来轨迹：(T_future,5)
        "time_steps": time_steps,  # 完整时间步：(T_history+T_future,)
        "T_history": T_history,  # 历史时间步数量
        "T_future": T_future  # 未来时间步数量
    }
    return visual_data


def compute_anomaly_points(
        visual_data: Dict[str, np.ndarray],
        feature_idx: int = 2  # 默认用高度特征计算异常（对应4.3章节高度偏差场景）
) -> np.ndarray:
    """
    计算异常偏离点：基于个体轨迹与群体平均轨迹的偏差，超过阈值视为异常
    依据：paper-architecter.pdf 4.3 章节异常场景定义（高度偏差、速度变化等）
    参数：
        visual_data：可视化数据字典（含个体/群体平均/群体标准差轨迹）
        feature_idx：用于计算异常的特征索引（0=纬度,1=经度,2=高度,3=速度,4=航向）
    返回：
        anomaly_mask：异常点掩码，shape=(T_history,)，True=异常点
    """
    # 1. 提取个体与群体平均轨迹的目标特征
    individual_feat = visual_data["individual"][:, feature_idx]  # (T_history,)
    group_avg_feat = visual_data["group_avg"][:, feature_idx]  # (T_history,)
    group_std_feat = visual_data["group_std"][:, feature_idx]  # (T_history,)

    # 2. 计算个体与群体的偏差（欧氏距离，单特征即绝对差）
    feat_diff = np.abs(individual_feat - group_avg_feat)  # (T_history,)

    # 3. 异常阈值：1.5倍群体标准差（统计异常，可调整）
    anomaly_threshold = VIS_CONFIG["anomaly_threshold"] * group_std_feat
    # 避免标准差为0的情况（群体轨迹完全一致）
    anomaly_threshold = np.maximum(anomaly_threshold, 1e-3)

    # 4. 生成异常点掩码
    anomaly_mask = feat_diff > anomaly_threshold  # (T_history,)
    print(
        f"检测到异常点数量：{np.sum(anomaly_mask)} / {visual_data['T_history']}（基于{VIS_CONFIG['feature_labels'].values()[feature_idx]}偏差）")
    return anomaly_mask


def plot_traj_lat_lon(
        visual_data: Dict[str, np.ndarray],
        anomaly_mask: Optional[np.ndarray] = None,
        save_path: str = "../results/visualization/traj_lat_lon.png"
) -> None:
    """
    绘制经纬度轨迹对比图（最直观的航线展示，对应论文4.3章节航线偏差场景）
    元素：个体轨迹（蓝）、群体平均轨迹（绿）、预测轨迹（橙）、异常点（紫）
    """
    # 1. 提取经纬度数据（纬度=0，经度=1）
    # 历史部分
    ind_lat, ind_lon = visual_data["individual"][:, 0], visual_data["individual"][:, 1]
    group_lat, group_lon = visual_data["group_avg"][:, 0], visual_data["group_avg"][:, 1]
    # 未来部分（预测轨迹）
    pred_lat, pred_lon = visual_data["predicted"][:, 0], visual_data["predicted"][:, 1] if visual_data[
                                                                                               "T_future"] > 0 else (
        None, None)
    # 真实未来轨迹（可选）
    true_future_lat, true_future_lon = (visual_data["true_future"][:, 0], visual_data["true_future"][:, 1]) if \
    visual_data["true_future"] is not None else (None, None)

    # 2. 创建画布
    fig, ax = plt.subplots(1, 1, figsize=VIS_CONFIG["figure_size"], dpi=VIS_CONFIG["dpi"])

    # 3. 绘制轨迹
    # 群体平均轨迹（虚线绿）
    ax.plot(group_lon, group_lat,
            color=VIS_CONFIG["colors"]["group_avg"],
            linestyle=VIS_CONFIG["line_styles"]["group_avg"],
            linewidth=VIS_CONFIG["line_width"],
            label=f'群体平均轨迹（{np.sum(~anomaly_mask) if anomaly_mask is not None else visual_data["T_history"]}个正常点）')
    # 个体轨迹（实线蓝）
    ax.plot(ind_lon, ind_lat,
            color=VIS_CONFIG["colors"]["individual"],
            linestyle=VIS_CONFIG["line_styles"]["individual"],
            linewidth=VIS_CONFIG["line_width"],
            label=f'个体轨迹（{np.sum(anomaly_mask) if anomaly_mask is not None else 0}个异常点）')
    # 预测未来轨迹（点划线橙）
    if pred_lat is not None and len(pred_lat) > 0:
        # 连接历史与预测轨迹（用虚线过渡）
        ax.plot([ind_lon[-1], pred_lon[0]], [ind_lat[-1], pred_lat[0]],
                color=VIS_CONFIG["colors"]["predicted"],
                linestyle="--", alpha=0.5)
        # 绘制预测轨迹
        ax.plot(pred_lon, pred_lat,
                color=VIS_CONFIG["colors"]["predicted"],
                linestyle=VIS_CONFIG["line_styles"]["predicted"],
                linewidth=VIS_CONFIG["line_width"],
                label=f'预测未来轨迹（{visual_data["T_future"]}个时间步）')
    # 真实未来轨迹（实线红，可选，用于对比）
    if true_future_lat is not None and len(true_future_lat) > 0:
        ax.plot(true_future_lon, true_future_lat,
                color=VIS_CONFIG["colors"]["true_future"],
                linestyle=VIS_CONFIG["line_styles"]["true_future"],
                linewidth=VIS_CONFIG["line_width"] - 0.5,
                label=f'真实未来轨迹（对比用）')

    # 4. 标注异常点（紫色圆点）
    if anomaly_mask is not None:
        anomaly_lon = ind_lon[anomaly_mask]
        anomaly_lat = ind_lat[anomaly_mask]
        ax.scatter(anomaly_lon, anomaly_lat,
                   color=VIS_CONFIG["colors"]["anomaly_point"],
                   s=50, alpha=0.8, edgecolors="black", linewidths=0.5,
                   label=f'异常偏离点（{np.sum(anomaly_mask)}个）')

    # 5. 设置图表属性
    ax.set_xlabel(VIS_CONFIG["feature_labels"]["longitude"], fontsize=12)
    ax.set_ylabel(VIS_CONFIG["feature_labels"]["latitude"], fontsize=12)
    ax.set_title("个体轨迹-群体平均轨迹-预测轨迹对比（经纬度视图）", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    # 6. 保存图片
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, format=VIS_CONFIG["save_format"], bbox_inches="tight")
    plt.close()
    print(f"✅ 经纬度轨迹对比图保存至：{save_path}")


def plot_traj_feature_time(
        visual_data: Dict[str, np.ndarray],
        anomaly_mask: Optional[np.ndarray] = None,
        feature_idx: int = 2,  # 0=纬度,1=经度,2=高度,3=速度,4=航向
        save_path: str = "../results/visualization/traj_feature_time.png"
) -> None:
    """
    绘制“特征-时间”对比图（如高度-时间、速度-时间，对应论文4.3章节高度偏差/速度异常场景）
    """
    # 1. 提取数据
    feature_name = VIS_CONFIG["feature_labels"].values()[feature_idx]
    time_steps = visual_data["time_steps"]
    T_history = visual_data["T_history"]

    # 历史部分特征
    ind_feat = visual_data["individual"][:, feature_idx]
    group_feat = visual_data["group_avg"][:, feature_idx]
    group_std_feat = visual_data["group_std"][:, feature_idx]
    # 未来部分特征
    pred_feat = visual_data["predicted"][:, feature_idx] if visual_data["T_future"] > 0 else None
    true_future_feat = visual_data["true_future"][:, feature_idx] if visual_data["true_future"] is not None else None

    # 2. 创建画布
    fig, ax = plt.subplots(1, 1, figsize=VIS_CONFIG["figure_size"], dpi=VIS_CONFIG["dpi"])

    # 3. 绘制群体平均特征+标准差区间（绿色阴影，代表正常范围）
    ax.plot(time_steps[:T_history], group_feat,
            color=VIS_CONFIG["colors"]["group_avg"],
            linestyle=VIS_CONFIG["line_styles"]["group_avg"],
            linewidth=VIS_CONFIG["line_width"],
            label="群体平均特征")
    # 群体标准差区间（±1.5倍标准差，异常阈值范围）
    ax.fill_between(time_steps[:T_history],
                    group_feat - VIS_CONFIG["anomaly_threshold"] * group_std_feat,
                    group_feat + VIS_CONFIG["anomaly_threshold"] * group_std_feat,
                    color=VIS_CONFIG["colors"]["group_avg"], alpha=0.2, label="群体正常范围（±1.5σ）")

    # 4. 绘制个体特征
    ax.plot(time_steps[:T_history], ind_feat,
            color=VIS_CONFIG["colors"]["individual"],
            linestyle=VIS_CONFIG["line_styles"]["individual"],
            linewidth=VIS_CONFIG["line_width"],
            label="个体特征")

    # 5. 绘制预测未来特征
    if pred_feat is not None and len(pred_feat) > 0:
        # 连接历史与预测
        ax.plot([time_steps[T_history - 1], time_steps[T_history]],
                [ind_feat[-1], pred_feat[0]],
                color=VIS_CONFIG["colors"]["predicted"], linestyle="--", alpha=0.5)
        # 绘制预测特征
        ax.plot(time_steps[T_history:], pred_feat,
                color=VIS_CONFIG["colors"]["predicted"],
                linestyle=VIS_CONFIG["line_styles"]["predicted"],
                linewidth=VIS_CONFIG["line_width"],
                label=f'预测未来特征（{visual_data["T_future"]}个时间步）')

    # 6. 绘制真实未来特征（可选）
    if true_future_feat is not None and len(true_future_feat) > 0:
        ax.plot(time_steps[T_history:], true_future_feat,
                color=VIS_CONFIG["colors"]["true_future"],
                linestyle=VIS_CONFIG["line_styles"]["true_future"],
                linewidth=VIS_CONFIG["line_width"] - 0.5,
                label="真实未来特征（对比用）")

    # 7. 标注异常点
    if anomaly_mask is not None:
        anomaly_time = time_steps[:T_history][anomaly_mask]
        anomaly_feat_val = ind_feat[anomaly_mask]
        ax.scatter(anomaly_time, anomaly_feat_val,
                   color=VIS_CONFIG["colors"]["anomaly_point"],
                   s=50, alpha=0.8, edgecolors="black", linewidths=0.5,
                   label=f'异常偏离点（{np.sum(anomaly_mask)}个）')

    # 8. 设置图表属性
    ax.set_xlabel(VIS_CONFIG["feature_labels"]["time"], fontsize=12)
    ax.set_ylabel(feature_name, fontsize=12)
    ax.set_title(f"个体-群体-预测特征对比（{feature_name}-时间视图）", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    # 9. 保存图片
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, format=VIS_CONFIG["save_format"], bbox_inches="tight")
    plt.close()
    print(f"✅ {feature_name}-时间对比图保存至：{save_path}")


def plot_anomaly_summary(
        visual_data: Dict[str, np.ndarray],
        anomaly_mask: np.ndarray,
        anomaly_prob: float,
        is_anomaly: bool,
        save_path: str = "../results/visualization/anomaly_summary.png"
) -> None:
    """
    绘制异常总结图（整合经纬度、高度-时间、速度-时间三个子图，对应论文4.3章节多维度异常展示）
    """
    # 创建2x2子图（经纬度、高度-时间、速度-时间、异常信息）
    fig = plt.figure(figsize=(20, 15), dpi=VIS_CONFIG["dpi"])

    # 1. 子图1：经纬度轨迹对比
    ax1 = plt.subplot(2, 2, 1)
    ind_lat, ind_lon = visual_data["individual"][:, 0], visual_data["individual"][:, 1]
    group_lat, group_lon = visual_data["group_avg"][:, 0], visual_data["group_avg"][:, 1]
    pred_lat, pred_lon = visual_data["predicted"][:, 0], visual_data["predicted"][:, 1] if visual_data[
                                                                                               "T_future"] > 0 else (
        None, None)

    ax1.plot(group_lon, group_lat, color=VIS_CONFIG["colors"]["group_avg"], linestyle="--", linewidth=2,
             label="群体平均轨迹")
    ax1.plot(ind_lon, ind_lat, color=VIS_CONFIG["colors"]["individual"], linewidth=2, label="个体轨迹")
    if pred_lat is not None:
        ax1.plot(pred_lon, pred_lat, color=VIS_CONFIG["colors"]["predicted"], linestyle="-.", linewidth=2,
                 label="预测轨迹")
    # 标注异常点
    anomaly_lon, anomaly_lat = ind_lon[anomaly_mask], ind_lat[anomaly_mask]
    ax1.scatter(anomaly_lon, anomaly_lat, color=VIS_CONFIG["colors"]["anomaly_point"], s=50, alpha=0.8,
                label=f"异常点（{np.sum(anomaly_mask)}个）")
    ax1.set_xlabel("经度")
    ax1.set_ylabel("纬度")
    ax1.set_title("经纬度轨迹对比", fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 2. 子图2：高度-时间对比
    ax2 = plt.subplot(2, 2, 2)
    time_steps = visual_data["time_steps"]
    T_history = visual_data["T_history"]
    ind_alt = visual_data["individual"][:, 2]
    group_alt = visual_data["group_avg"][:, 2]
    group_alt_std = visual_data["group_std"][:, 2]
    pred_alt = visual_data["predicted"][:, 2] if visual_data["T_future"] > 0 else None

    ax2.plot(time_steps[:T_history], group_alt, color=VIS_CONFIG["colors"]["group_avg"], linestyle="--", linewidth=2,
             label="群体平均高度")
    ax2.fill_between(time_steps[:T_history], group_alt - 1.5 * group_alt_std, group_alt + 1.5 * group_alt_std,
                     color="green", alpha=0.2, label="群体正常范围")
    ax2.plot(time_steps[:T_history], ind_alt, color=VIS_CONFIG["colors"]["individual"], linewidth=2, label="个体高度")
    if pred_alt is not None:
        ax2.plot(time_steps[T_history:], pred_alt, color=VIS_CONFIG["colors"]["predicted"], linestyle="-.", linewidth=2,
                 label="预测高度")
    ax2.scatter(time_steps[:T_history][anomaly_mask], ind_alt[anomaly_mask],
                color=VIS_CONFIG["colors"]["anomaly_point"], s=50, alpha=0.8)
    ax2.set_xlabel("相对时间（s）")
    ax2.set_ylabel("气压高度（m）")
    ax2.set_title("高度-时间对比", fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 3. 子图3：速度-时间对比
    ax3 = plt.subplot(2, 2, 3)
    ind_speed = visual_data["individual"][:, 3]
    group_speed = visual_data["group_avg"][:, 3]
    group_speed_std = visual_data["group_std"][:, 3]
    pred_speed = visual_data["predicted"][:, 3] if visual_data["T_future"] > 0 else None

    ax3.plot(time_steps[:T_history], group_speed, color=VIS_CONFIG["colors"]["group_avg"], linestyle="--", linewidth=2,
             label="群体平均速度")
    ax3.fill_between(time_steps[:T_history], group_speed - 1.5 * group_speed_std, group_speed + 1.5 * group_speed_std,
                     color="green", alpha=0.2, label="群体正常范围")
    ax3.plot(time_steps[:T_history], ind_speed, color=VIS_CONFIG["colors"]["individual"], linewidth=2, label="个体速度")
    if pred_speed is not None:
        ax3.plot(time_steps[T_history:], pred_speed, color=VIS_CONFIG["colors"]["predicted"], linestyle="-.",
                 linewidth=2, label="预测速度")
    ax3.scatter(time_steps[:T_history][anomaly_mask], ind_speed[anomaly_mask],
                color=VIS_CONFIG["colors"]["anomaly_point"], s=50, alpha=0.8)
    ax3.set_xlabel("相对时间（s）")
    ax3.set_ylabel("速度（km/h）")
    ax3.set_title("速度-时间对比", fontweight="bold")
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. 子图4：异常信息总结
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis("off")  # 关闭坐标轴
    # 异常信息文本
    anomaly_text = f"""
    异常检测结果总结
    ======================================
    异常概率：{anomaly_prob:.4f}
    异常判断：{'是' if is_anomaly else '否'}（阈值=0.5）
    异常点数量：{np.sum(anomaly_mask)} / {visual_data['T_history']}
    异常检测维度：高度偏差 + 速度异常
    群体规模：{visual_data['group_avg'].shape[0]}个时间步（群体平均）
    预测未来时间步：{visual_data['T_future']}个
    ======================================
    注：异常点基于个体与群体平均轨迹的偏差（>1.5σ）
    """
    ax4.text(0.1, 0.5, anomaly_text, fontsize=12, verticalalignment="center",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

    # 保存图片
    plt.suptitle("IGCAN 异常轨迹检测结果可视化（对应 paper-architecter.pdf 4.3 章节）", fontsize=16, fontweight="bold")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, format=VIS_CONFIG["save_format"], bbox_inches="tight")
    plt.close()
    print(f"✅ 异常总结可视化图保存至：{save_path}")


# --------------------------
# 主函数：示例可视化流程（加载数据→计算异常点→绘制所有图表）
# --------------------------
def main():
    import os
    # 1. 模拟可视化数据（实际使用时替换为真实数据：模型输出+原始轨迹）
    T_history = 50  # 历史时间步
    T_future = 15  # 未来时间步
    N_group = 8  # 群体内航班数

    # 生成个体轨迹（含高度异常：中间部分高度突然下降）
    individual_traj = np.zeros((T_history, 5))
    individual_traj[:, 0] = np.linspace(30.0, 30.5, T_history)  # 纬度
    individual_traj[:, 1] = np.linspace(120.0, 120.5, T_history)  # 经度
    individual_traj[:, 2] = np.linspace(10000, 10500, T_history)  # 高度（正常趋势）
    individual_traj[20:30, 2] -= 1000  # 20-30步高度异常下降
    individual_traj[:, 3] = np.linspace(800, 850, T_history)  # 速度
    individual_traj[:, 4] = np.linspace(90, 95, T_history)  # 航向

    # 生成群体轨迹（围绕个体轨迹，无异常）
    group_trajs = []
    for _ in range(N_group):
        group_traj = individual_traj + np.random.normal(0, 50, (T_history, 5))  # 加噪声
        group_traj[20:30, 2] = np.linspace(10200, 10300, 10)  # 群体无高度异常
        group_trajs.append(group_traj)

    # 生成预测未来轨迹（基于个体历史趋势）
    pred_traj = np.zeros((T_future, 5))
    pred_traj[:, 0] = np.linspace(30.5, 30.8, T_future)  # 纬度延续
    pred_traj[:, 1] = np.linspace(120.5, 120.8, T_future)  # 经度延续
    pred_traj[:, 2] = np.linspace(10500, 10800, T_future)  # 高度延续
    pred_traj[:, 3] = np.linspace(850, 880, T_future)  # 速度延续
    pred_traj[:, 4] = np.linspace(95, 100, T_future)  # 航向延续

    # 生成真实未来轨迹（可选）
    true_future_traj = pred_traj + np.random.normal(0, 30, (T_future, 5))

    # 2. 准备可视化数据
    visual_data = prepare_visual_data(
        individual_traj=individual_traj,
        group_trajs=group_trajs,
        pred_traj=pred_traj,
        true_future_traj=true_future_traj,
        time_steps=np.arange(T_history + T_future)
    )

    # 3. 计算异常点（基于高度特征）
    anomaly_mask = compute_anomaly_points(visual_data, feature_idx=2)

    # 4. 模拟模型输出的异常结果
    anomaly_prob = 0.85  # 异常概率（高）
    is_anomaly = True  # 异常判断

    # 5. 绘制可视化图表
    plot_traj_lat_lon(
        visual_data=visual_data,
        anomaly_mask=anomaly_mask,
        save_path="../results/visualization/traj_lat_lon.png"
    )

    plot_traj_feature_time(
        visual_data=visual_data,
        anomaly_mask=anomaly_mask,
        feature_idx=2,  # 高度-时间
        save_path="../results/visualization/traj_altitude_time.png"
    )

    plot_traj_feature_time(
        visual_data=visual_data,
        anomaly_mask=anomaly_mask,
        feature_idx=3,  # 速度-时间
        save_path="../results/visualization/traj_speed_time.png"
    )

    plot_anomaly_summary(
        visual_data=visual_data,
        anomaly_mask=anomaly_mask,
        anomaly_prob=anomaly_prob,
        is_anomaly=is_anomaly,
        save_path="../results/visualization/anomaly_summary.png"
    )

    print("\n✅ 所有可视化图表生成完成！路径：../results/visualization/")


if __name__ == "__main__":
    main()