import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------
# 基础配置：确保中文显示正常
# --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False


def analyze_icao_label_ratio(unified_csv_path, output_stats_path='icao_label_ratio_stats.csv'):
    """
    分析统一轨迹点数后，每个icao号的正常/异常标签比例

    参数:
    unified_csv_path: 统一点数后的CSV文件路径
    output_stats_path: 统计结果保存路径
    """
    # --------------------------
    # 1. 读取数据并预处理
    # --------------------------
    # 读取统一点数后的文件，强制icao号为字符串，labels为整数
    try:
        df = pd.read_csv(
            unified_csv_path,
            dtype={'icao号': str, 'labels': int},  # 确保标签为整数（0/1）
            low_memory=False
        )
    except ValueError as e:
        raise ValueError(f"读取数据失败：{e}\n可能原因：labels列包含非整数数据，请检查原始打标逻辑")

    # 检查必要列是否存在
    required_cols = ['icao号', 'labels']
    if not set(required_cols).issubset(df.columns):
        missing = [col for col in required_cols if col not in df.columns]
        raise ValueError(f"CSV文件缺少必要列：{missing}")

    # --------------------------
    # 2. 按icao号分组统计标签分布
    # --------------------------
    # 对每个航班的labels列进行计数（0和1的数量）
    icao_label_counts = df.groupby('icao号')['labels'].value_counts().unstack(fill_value=0)
    # 确保列名是0和1（防止某些航班只有一种标签导致列缺失）
    for label in [0, 1]:
        if label not in icao_label_counts.columns:
            icao_label_counts[label] = 0

    # 计算每个航班的总点数和正常/异常比例
    icao_label_counts['总点数'] = icao_label_counts[0] + icao_label_counts[1]
    icao_label_counts['正常比例(%)'] = (icao_label_counts[0] / icao_label_counts['总点数'] * 100).round(2)
    icao_label_counts['异常比例(%)'] = (icao_label_counts[1] / icao_label_counts['总点数'] * 100).round(2)

    # 重命名列，便于阅读
    icao_label_counts = icao_label_counts.rename(columns={
        0: '正常数量(0)',
        1: '异常数量(1)'
    }).reset_index()

    # --------------------------
    # 3. 检测异常数据（同一航班标签不一致）
    # --------------------------
    # 筛选出同时存在0和1标签的航班（正常情况下应无此类航班）
    mixed_label_icaos = icao_label_counts[
        (icao_label_counts['正常数量(0)'] > 0) &
        (icao_label_counts['异常数量(1)'] > 0)
        ]

    if not mixed_label_icaos.empty:
        print("\n" + "!" * 60)
        print(f"警告：发现 {len(mixed_label_icaos)} 个航班存在混合标签（同时有0和1），可能是打标或统一点数错误！")
        print("问题航班icao号：", mixed_label_icaos['icao号'].tolist())
        print("!" * 60 + "\n")

    # --------------------------
    # 4. 输出统计结果
    # --------------------------
    print("=" * 60)
    print("每个航班（icao号）的标签分布统计结果")
    print("=" * 60)
    print(f"统计航班总数：{len(icao_label_counts)}")
    print(f"正常航班（仅0标签）：{sum(icao_label_counts['异常数量(1)'] == 0)} 个")
    print(f"异常航班（仅1标签）：{sum(icao_label_counts['正常数量(0)'] == 0)} 个")
    print(f"混合标签航班（同时有0和1）：{len(mixed_label_icaos)} 个")
    print("\n前5个航班的详细分布：")
    print(icao_label_counts.head().to_string(index=False))  # 显示前5行
    print("=" * 60)

    # --------------------------
    # 5. 可视化标签分布
    # --------------------------
    # 选择前20个航班（避免航班过多导致图表拥挤）
    plot_data = icao_label_counts.head(20)
    if len(plot_data) == 0:
        print("无数据可可视化")
        return icao_label_counts

    # 绘制堆叠柱状图
    plt.figure(figsize=(15, 8))
    bar_width = 0.6
    x = np.arange(len(plot_data))

    # 正常标签（0）的柱形
    plt.bar(
        x, plot_data['正常数量(0)'],
        width=bar_width, label='正常(0)',
        color='#1f77b4', alpha=0.8
    )
    # 异常标签（1）的柱形（堆叠在正常标签上方）
    plt.bar(
        x, plot_data['异常数量(1)'],
        width=bar_width, label='异常(1)',
        bottom=plot_data['正常数量(0)'],  # 堆叠在正常标签上
        color='#ff7f0e', alpha=0.8
    )

    # 添加标签和标题
    plt.xticks(x, plot_data['icao号'], rotation=45, ha='right')  # 旋转icao号标签，避免重叠
    plt.xlabel('航班icao号', fontsize=12)
    plt.ylabel('标签数量', fontsize=12)
    plt.title('航班标签分布（前20个航班）', fontsize=14)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --------------------------
    # 6. 保存统计结果
    # --------------------------
    icao_label_counts.to_csv(output_stats_path, index=False, encoding='utf-8')
    print(f"\n统计结果已保存至：{output_stats_path}")

    return icao_label_counts


# --------------------------
# 使用示例
# --------------------------
if __name__ == "__main__":
    # 替换为你的“统一点数后+带标签”的CSV文件路径
    UNIFIED_CSV_PATH = "unified_trajectories.csv"
    # 执行分析
    label_ratio_stats = analyze_icao_label_ratio(UNIFIED_CSV_PATH)