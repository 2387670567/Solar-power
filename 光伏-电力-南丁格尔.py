import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# 1. 纯硬编码数据 (不再需要读取外部文件)
years = [2020, 2025, 2030, 2035, 2040, 2045, 2050]
n_years = len(years)

# 全球数据 (Ratio1 和 Ratio2)
global_data = {
    'CPS': {
        'Ratio1': [9.102564, 22.390526, 30.019625, 40.244450, 43.961842, 45.789574, 47.697039],
        'Ratio2': [0.192308, 1.854402, 3.613724, 7.054128, 8.163438, 8.821845, 9.536644]
    },
    'STEPS': {
        'Ratio1': [9.102564, 22.473963, 30.675693, 41.879493, 46.586691, 48.777150, 51.071271],
        'Ratio2': [0.192308, 1.872830, 3.818851, 7.813091, 9.093041, 9.842451, 10.649694]
    },
    'NZE': {
        'Ratio1': [9.102564, 22.711409, 33.379775, 47.073667, 51.586889, 52.961113, 54.370829],
        'Ratio2': [0.192308, 1.923937, 4.760246, 10.865472, 11.908891, 12.366852, 12.841769]
    }
}

# 中国数据 (Ratio1 和 Ratio2)
china_data = {
    'CPS': {
        'Ratio1': [17.921147, 27.847604, 35.986965, 42.623988, 44.696179, 46.528525, 48.268182],
        'Ratio2': [0.215054, 1.531815, 2.909683, 5.060729, 6.264356, 6.216362, 6.143921]
    },
    'STEPS': {
        'Ratio1': [17.921147, 27.895149, 36.135025, 42.538737, 46.027650, 47.468656, 48.811227],
        'Ratio2': [0.215054, 1.564945, 3.194382, 5.959476, 6.451613, 6.641803, 6.812453]
    },
    'NZE': {
        'Ratio1': [17.921147, 27.929312, 36.308440, 42.706825, 45.497059, 46.628399, 47.676570],
        'Ratio2': [0.215054, 1.575106, 3.157256, 5.792065, 7.085666, 7.401813, 7.710497]
    }
}

# 2. 定制 2020-2050 逐渐加重的渐变色（7个年份级配）
# CPS: 浅青绿到深海青 (Teal)
cps_colors = ['#E0F2F1', '#B2DFDB', '#80CBC4', '#4DB6AC', '#26A69A', '#009688', '#00796B']
# STEPS: 柔砂金到焦糖琥珀橙 (Amber/Orange)
steps_colors = ['#FFF8E1', '#FFECB3', '#FFE082', '#FFD54F', '#FFCA28', '#FFB300', '#FF8F00']
# NZE: 少女粉到深蔓越莓红 (Rose/Red)
nze_colors = ['#FCE4EC', '#F8BBD0', '#F48FB1', '#F06292', '#EC407A', '#E91E63', '#C2185B']

color_map = {
    'CPS': cps_colors,
    'STEPS': steps_colors,
    'NZE': nze_colors
}

# 3. 极坐标空间布局 (3个情景各占一个大区，区间留空格)
start_angles_deg = [0, 120, 240]
year_width_deg = 100.0 / n_years  # 约 14.28 度 / 柱
year_width_rad = np.radians(year_width_deg)

# 样式全局化
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = 'none'
plt.rcParams['pdf.fonttype'] = 42

# 构建 2x2 极坐标布局画布
fig, axes = plt.subplots(2, 2, figsize=(16, 16), subplot_kw={'projection': 'polar'})
plt.subplots_adjust(wspace=0.35, hspace=0.42)

targets = [
    {
        'title': 'Global - Solar PV Ratio (Ratio 1 %)',
        'data': global_data,
        'col': 'Ratio1',
        'ax': axes[0, 0],
        'label': 'a'
    },
    {
        'title': 'Global - Battery Storage Ratio (Ratio 2 %)',
        'data': global_data,
        'col': 'Ratio2',
        'ax': axes[0, 1],
        'label': 'b'
    },
    {
        'title': 'China - Solar PV Ratio (Ratio 1 %)',
        'data': china_data,
        'col': 'Ratio1',
        'ax': axes[1, 0],
        'label': 'c'
    },
    {
        'title': 'China - Battery Storage Ratio (Ratio 2 %)',
        'data': china_data,
        'col': 'Ratio2',
        'ax': axes[1, 1],
        'label': 'd'
    }
]

# 4. 循环绘制四幅极坐标图并美化
for t in targets:
    ax = t['ax']
    col = t['col']
    dataset = t['data']

    # 彻底关闭网格背景和极径、极角自带刻度标签
    ax.grid(False)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.spines['polar'].set_visible(False)

    # 分别绘制 3 大情景
    for idx, sc in enumerate(['CPS', 'STEPS', 'NZE']):
        vals = dataset[sc][col]
        sc_colors = color_map[sc]
        sc_start_deg = start_angles_deg[idx]

        # 绘制每一个年份
        for y_idx in range(n_years):
            val = vals[y_idx]
            bar_center_deg = sc_start_deg + (y_idx * year_width_deg) + (year_width_deg / 2.0)
            bar_center_rad = np.radians(bar_center_deg)

            # 使用对应年份阶段的加深颜色
            color = sc_colors[y_idx]

            # 绘制极坐标玫瑰花瓣
            ax.bar(bar_center_rad, val, width=year_width_rad,
                   color=color, alpha=0.95, edgecolor='white', linewidth=0.4)

            # 【核心改进】在每个花瓣外部精确标注占比（%）
            # 动态计算百分比数值偏置，防止覆盖图形
            offset_val = val + (max(vals) * 0.08)

            # 对极坐标不同角度象限的文本进行精细水平对齐，确保文本不交错
            angle_deg = bar_center_deg % 360
            if 90 <= angle_deg <= 270:
                ha = 'right'
            else:
                ha = 'left'

            # 当数值极小时（如 0.2%），防止文字贴紧中心重叠，给与合理的最小半径限制
            if offset_val < max(vals) * 0.15:
                offset_val = max(vals) * 0.15

            ax.text(bar_center_rad, offset_val, f"{val:.1f}%",
                    color='#333333', fontsize=8.5, fontweight='bold',
                    va='center', ha=ha)

    # 标记子图 A, B, C, D
    ax.text(-0.15, 1.15, t['label'], transform=ax.transAxes,
            fontsize=18, fontweight='bold', color='#222222', va='bottom', ha='right')

    # 子图主标题
    ax.set_title(t['title'], fontsize=13, fontweight='bold', pad=35, color='#2c3e50')

# 5. 优雅统一图例 (指示渐变颜色方向)
legend_elements = [
    Patch(facecolor=color_map['CPS'][-2], edgecolor='none', label='CPS (Gradually darkens: 2020 → 2050)'),
    Patch(facecolor=color_map['STEPS'][-2], edgecolor='none', label='STEPS (Gradually darkens: 2020 → 2050)'),
    Patch(facecolor=color_map['NZE'][-2], edgecolor='none', label='NZE (Gradually darkens: 2020 → 2050)')
]
fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.03),
           ncol=3, frameon=True, facecolor='white', edgecolor='none', fontsize=11)
plt.subplots_adjust(bottom=0.08)

# 6. 生成并保存极高保真度的 PDF 照片
output_path = 'nightingale_rose_elegant_darkening.pdf'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()