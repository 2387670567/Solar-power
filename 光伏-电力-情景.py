import matplotlib.pyplot as plt
import numpy as np

# 1. 设置 Nature/Science 高学术质感绘图参数
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.color'] = '#333333'
plt.rcParams['ytick.color'] = '#333333'
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'
plt.rcParams['pdf.fonttype'] = 42  # 保持 PDF 中的文字可编辑和高保真

years = [2020, 2025, 2030, 2035, 2040, 2045, 2050]

# --- 完整硬编码数据 ---
global_data = {
    'CPS': {
        'Solar PV': [710, 2439, 4436, 8067, 10415, 11990, 13804],
        'Wind': [740, 1218, 1763, 2552, 2995, 3266, 3561],
        'Hydro': [1170, 1461, 1590, 1730, 1891, 2028, 2174],
        'Battery Storage': [15, 202, 534, 1414, 1934, 2310, 2760],
        'Bioenergy': [130, 186, 214, 247, 274, 299, 327]
    },
    'STEPS': {
        'Solar PV': [710, 2460, 4667, 8855, 11922, 13901, 16209],
        'Wind': [740, 1227, 1841, 2763, 3290, 3621, 3985],
        'Hydro': [1170, 1463, 1598, 1746, 1924, 2074, 2236],
        'Battery Storage': [15, 205, 581, 1652, 2327, 2805, 3380],
        'Bioenergy': [130, 187, 220, 258, 299, 321, 345]
    },
    'NZE': {
        'Solar PV': [710, 2538, 5632, 12499, 17847, 20783, 24201],
        'Wind': [740, 1282, 2400, 4494, 6030, 6946, 8001],
        'Hydro': [1170, 1483, 1738, 2037, 2317, 2462, 2616],
        'Battery Storage': [15, 215, 788, 2885, 4120, 4853, 5716],
        'Bioenergy': [130, 195, 284, 413, 522, 593, 674]
    }
}

china_data = {
    'CPS': {
        'Solar PV': [250, 709, 1546, 3369, 4281, 5187, 6285],
        'Wind': [280, 567, 897, 1419, 1505, 1629, 1763],
        'Hydro': [370, 385, 400, 420, 435, 450, 470],
        'Battery Storage': [3, 39, 125, 400, 600, 693, 800]
    },
    'STEPS': {
        'Solar PV': [250, 713, 1595, 3569, 4994, 5982, 7165],
        'Wind': [280, 568, 914, 1468, 1609, 1745, 1893],
        'Hydro': [370, 385, 400, 420, 435, 450, 470],
        'Battery Storage': [3, 40, 141, 500, 700, 837, 1000]
    },
    'NZE': {
        'Solar PV': [250, 727, 1794, 4424, 6421, 7717, 9275],
        'Wind': [280, 580, 1026, 1816, 2076, 2274, 2491],
        'Hydro': [370, 385, 400, 420, 435, 450, 470],
        'Battery Storage': [3, 41, 156, 600, 1000, 1225, 1500]
    }
}

# 浅色系过渡 (莫兰迪/马卡龙柔和色调)
colors_stack = ['#A8D8B9', '#85C1E9', '#FAD7A0', '#D7BDE2', '#F1948A']
labels_stack = ['Solar PV', 'Wind', 'Hydro', 'Battery Storage', 'Bioenergy/Others']

# ==========================================
# 绘制图 1：2 x 3 场景堆叠面积图 (a - f)
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(14, 9.5), sharex=True)
plt.subplots_adjust(hspace=0.28, wspace=0.22)

regions = ['Global', 'China']
scenarios = ['CPS', 'STEPS', 'NZE']
labels_abc = [['a', 'b', 'c'], ['d', 'e', 'f']]

for r_idx, region in enumerate(regions):
    data_source = global_data if region == 'Global' else china_data
    for s_idx, scenario in enumerate(scenarios):
        ax = axes[r_idx, s_idx]
        sc_data = data_source[scenario]

        pv = np.array(sc_data['Solar PV'])
        wind = np.array(sc_data['Wind'])
        hydro = np.array(sc_data['Hydro'])
        battery = np.array(sc_data['Battery Storage'])
        others = np.array(sc_data['Bioenergy']) if 'Bioenergy' in sc_data else np.zeros_like(pv)

        ax.stackplot(years, pv, wind, hydro, battery, others,
                     colors=colors_stack, labels=labels_stack,
                     alpha=0.85, edgecolor='white', linewidth=0.3)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.3, color='#cccccc')

        # 标注 a, b, c, d, e, f (左上角外侧，学术界经典排版)
        ax.text(-0.05, 1.05, labels_abc[r_idx][s_idx], transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='bottom', ha='right', color='#333333')

        ax.set_title(f"{region} - {scenario}", fontsize=11, fontweight='bold', pad=8, color='#2c3e50')
        if r_idx == 1:
            ax.set_xlabel("Year", fontsize=10)
        if s_idx == 0:
            ax.set_ylabel("Capacity (GW)", fontsize=10)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.03), ncol=5, frameon=False, fontsize=10)
plt.subplots_adjust(bottom=0.12)
plt.savefig('figure_1_stacked_scenarios.pdf', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# 绘制图 2：2 x 2 PV/储能趋势及 CAGR 图 (a - d)
# ==========================================
fig2, axes2 = plt.subplots(2, 2, figsize=(13, 10))
plt.subplots_adjust(hspace=0.32, wspace=0.25)

colors_scenarios = {'CPS': '#90B4CE', 'STEPS': '#F39C12', 'NZE': '#2ECC71'}


def calculate_cagr(start_val, end_val, periods):
    if start_val <= 0 or end_val <= 0: return 0.0
    return ((end_val / start_val) ** (1 / periods) - 1) * 100


targets = [
    ('Global', 'Solar PV', 'Solar PV Capacity (GW)', axes2[0, 0], 'a'),
    ('Global', 'Battery Storage', 'Battery Storage Capacity (GW)', axes2[0, 1], 'b'),
    ('China', 'Solar PV', 'Solar PV Capacity (GW)', axes2[1, 0], 'c'),
    ('China', 'Battery Storage', 'Battery Storage Capacity (GW)', axes2[1, 1], 'd')
]

for region, tech, ylabel, ax, label_letter in targets:
    data_source = global_data if region == 'Global' else china_data

    for scenario in scenarios:
        vals = data_source[scenario][tech]
        ax.plot(years, vals, label=scenario, color=colors_scenarios[scenario], linewidth=2.0, marker='o',
                markersize=3.5)
        ax.fill_between(years, vals, alpha=0.05, color=colors_scenarios[scenario])

        # 计算 CAGR
        val_2020, val_2030, val_2050 = vals[0], vals[2], vals[6]
        cagr_20_30 = calculate_cagr(val_2020, val_2030, 10)
        cagr_30_50 = calculate_cagr(val_2030, val_2050, 20)

        # 错位偏移，防止数据标签重合
        offset_factor = 0.07 if scenario == 'NZE' else -0.07 if scenario == 'CPS' else 0
        offset_y = val_2050 * offset_factor

        ax.text(2051.5, val_2050 + offset_y,
                f"{scenario}\n'20-'30: {cagr_20_30:.1f}%\n'30-'50: {cagr_30_50:.1f}%",
                fontsize=7.5, color=colors_scenarios[scenario], fontweight='bold', va='center')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.3, color='#cccccc')

    # 标注 a, b, c, d
    ax.text(-0.06, 1.05, label_letter, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='bottom', ha='right', color='#333333')

    ax.set_title(f"{region} - {tech} Growth & CAGR", fontsize=11, fontweight='bold', color='#2c3e50', pad=8)
    ax.set_xlabel("Year", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xlim(2018, 2063)
    ax.set_xticks(years)

    if region == 'Global' and tech == 'Solar PV':
        ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='none', fontsize=8.5)

plt.savefig('figure_2_pv_storage_cagr.pdf', dpi=300, bbox_inches='tight')
plt.close()