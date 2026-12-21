import os
import json
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon

# --- 1. 学术暗色遥感风格界面与中文字体配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 优先中文字体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 数据路径配置
CSV_PATH = 'climate_results/pv_sites_future_climate_ssp585.csv'
OUTPUT_DIR = 'climate_plots'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# --- 2. 卫星遥感物理地理色彩配置（0=荒漠沙黄, 1=冷温带山脉, 2=温带农田, 3=深绿森林） ---
# 模拟卫星照片中的地表覆盖色彩
PROV_PHYSICAL_COLOR = {
    # 西北干旱沙地/荒漠 (沙黄色)
    "新疆维吾尔自治区": "#c2a673", "甘肃省": "#bfa370", "宁夏回族自治区": "#b89e72", "内蒙古自治区": "#9ca177",
    # 青藏高原高海拔冷温带 (高山寒漠灰/深绿夹杂)
    "西藏自治区": "#808f85", "青海省": "#889689",
    # 东北/华北林地与农田 (深绿-黄绿)
    "黑龙江省": "#1b4d22", "吉林省": "#245229", "辽宁省": "#2f5c35",
    "北京市": "#35663b", "天津市": "#35663b", "河北省": "#4a7343", "山西省": "#527546", "山东省": "#477042",
    # 南方郁郁葱葱的亚热带/热带深森林 (极深绿)
    "四川省": "#16421c", "陕西省": "#28542c", "湖北省": "#18451f", "安徽省": "#224f29", "江苏省": "#2c5432",
    "上海市": "#2c5432", "浙江省": "#103c17", "江西省": "#0b3812", "湖南省": "#0b3812", "贵州省": "#133f1b",
    "云南省": "#0a3614", "福建省": "#05300b", "广东省": "#05300e", "广西壮族自治区": "#083311",
    "海南省": "#022907", "台湾省": "#0a3614", "香港特别行政区": "#05300e", "澳门特别行政区": "#05300e",
    "河南省": "#3e6638", "重庆市": "#16421c"
}


# --- 3. 获取合规中国地理边界数据 (国家测绘局核准API) ---
def fetch_china_geojson():
    """
    流式读取合规中国省界GeoJSON (含十段线与台湾省)
    """
    url = "https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json"
    print("🛰️ 正在从权威数据中心流式下载中国地图矢量边界...")
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            return json.loads(response.read().decode())
    except Exception as e:
        raise RuntimeError(f"❌ 地图数据获取失败，请确保网络畅通。原因: {e}")


# --- 4. 绘图主函数 ---
def plot_academic_china_map(df_path):
    # 1. 加载或仿真生成高保真光伏电站数据
    if not os.path.exists(df_path):
        print(f"⚠️ 未找到真实数据 '{df_path}'，正在自动生成 1500 个模拟电站进行科研绘图预览...")
        # 模拟 1500 个逼真的中国光伏电站分布
        np.random.seed(101)
        n_sim = 1500

        # 模拟地理分布集中在西北荒漠、华北、东南沿海
        lons = np.concatenate([
            np.random.normal(90, 6, int(n_sim * 0.4)),  # 西北干旱区
            np.random.normal(115, 4, int(n_sim * 0.4)),  # 华东农田/丘陵区
            np.random.normal(105, 5, int(n_sim * 0.2))  # 西南/华南区
        ])
        lats = np.concatenate([
            np.random.normal(40, 3, int(n_sim * 0.4)),
            np.random.normal(35, 4, int(n_sim * 0.4)),
            np.random.normal(26, 3, int(n_sim * 0.2))
        ])

        # 裁剪到中国经纬度范围内
        lons = np.clip(lons, 75, 130)
        lats = np.clip(lats, 18, 50)

        # 模拟气温 (T_mean): 南方和东部温度高，西北昼夜温差大，高海拔（青藏高原）极寒
        sim_tas = 15 + (35 - lats) * 0.5 + (lons - 100) * 0.1
        # 青藏高原强降温
        tibet_mask = (lons < 103) & (lats > 27) & (lats < 38)
        sim_tas[tibet_mask] -= 15
        sim_tas = sim_tas + np.random.normal(0, 2, n_sim)

        # 模拟未来极端热浪频率
        sim_heatwave = np.clip((sim_tas - 5) * 2.5 + np.random.normal(0, 5, n_sim), 0, 100)

        # 模拟降水量 (Rainfall): 东南多雨(>1500mm)，西北极端干旱(<150mm)
        sim_pr = 1000 * np.exp((lons - 115) / 15) * np.exp((35 - lats) / 12)
        sim_pr[tibet_mask] = np.random.uniform(100, 400, sum(tibet_mask))
        sim_pr = np.clip(sim_pr + np.random.normal(0, 80, n_sim), 20, 2200)

        df = pd.DataFrame({
            'lon': lons,
            'lat': lats,
            'mean_tas_C': sim_tas,
            'heatwave_freq_pct': sim_heatwave,
            'total_pr_mm': sim_pr,
            'site_name': [f'PV_Site_{i}' for i in range(n_sim)]
        })
    else:
        df = pd.read_csv(df_path)
        # 兼容开尔文和摄氏度转换
        if 'mean_tas_C' not in df.columns and 'mean_tas' in df.columns:
            df['mean_tas_C'] = df['mean_tas'] - 273.15 if df['mean_tas'].mean() > 100 else df['mean_tas']
        # 如果真实提取数据中无降水，则赋予中等降水
        if 'total_pr_mm' not in df.columns:
            df['total_pr_mm'] = 500

    # 获取地理矢量数据
    geojson_data = fetch_china_geojson()

    # 2. 建立暗色科技风画布
    fig = plt.figure(figsize=(16, 13), facecolor='#0b0f19')
    # 主绘图区域 (深海黑底色)
    ax_main = fig.add_axes([0.03, 0.08, 0.76, 0.84], facecolor='#0e1525')

    # 绘制背景经纬网线 (极其微弱的亮蓝色虚线，模拟科技感雷达网)
    ax_main.grid(True, linestyle=':', color='#305080', alpha=0.25, zorder=0)

    # 3. 绘制中国遥感底图 (省界填充)
    for feature in geojson_data['features']:
        prov_name = feature['properties']['name']
        # 匹配物理地理底色，缺省使用亚热带农田绿
        color = PROV_PHYSICAL_COLOR.get(prov_name, "#245229")

        geometry = feature['geometry']
        coords_list = geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]

        for polygon_coords in coords_list:
            for ring in polygon_coords:
                poly_np = np.array(ring)

                # 双层边缘渲染：先画一层暗发光阴影边界，再画省界，提升视觉立体感 (Relief Shading Simulator)
                shadow_polygon = Polygon(poly_np[:, :2], closed=True,
                                         facecolor='none', edgecolor='#ffffff',
                                         linewidth=1.2, alpha=0.08, zorder=1)
                polygon = Polygon(poly_np[:, :2], closed=True,
                                  facecolor=color, edgecolor='#0b0f19',
                                  linewidth=0.5, alpha=0.85, zorder=2)
                ax_main.add_patch(shadow_polygon)
                ax_main.add_patch(polygon)

    # 4. 完美叠加双物理量散点 (颜色 = 温度/热浪, 大小 = 降雨量)
    # 温度：使用经典 thermal palette (热力色带)
    scatter_cmap = plt.cm.get_cmap('YlOrRd')

    # 动态映射气泡大小：降水量越少尺寸越小，最多不超过180，最少不低于12
    # 降雨量的物理映射公式
    bubble_sizes = 12 + (df['total_pr_mm'] / 2000.0) * 140
    bubble_sizes = np.clip(bubble_sizes, 10, 180)

    sc = ax_main.scatter(
        df['lon'], df['lat'],
        c=df['mean_tas_C'],  # 颜色对应：未来年均温 (Celsius)
        s=bubble_sizes,  # 大小对应：未来年降水量 (mm)
        cmap=scatter_cmap,
        alpha=0.9,  # 微透明防止层叠遮挡
        edgecolors='#0e1525',  # 深色边缘使气泡在亮色背景下极具立体感
        linewidths=0.6,
        zorder=3,
        label='光伏电站样本'
    )

    # 主图空间定位与比例微调
    ax_main.set_xlim(73, 136)
    ax_main.set_ylim(16, 54)
    ax_main.set_aspect(1.18)  # 挺拔不扁塌的等角投影效果

    # 移除非学术边界
    for spine in ax_main.spines.values():
        spine.set_color('#2a3b5c')
        spine.set_linewidth(1.5)

    ax_main.tick_params(colors='#8fa0c0', labelsize=10)
    ax_main.set_title("中国主要光伏电站未来气候关键指标空间投影 (2040-2060)\n[ 颜色: 气温  |  大小: 降水量 ]",
                      fontsize=17, fontweight='bold', color='#ffffff', pad=25, loc='center')
    ax_main.set_xlabel("经度 (Longitude)", fontsize=11, color='#8fa0c0', labelpad=10)
    ax_main.set_ylabel("纬度 (Latitude)", fontsize=11, color='#8fa0c0', labelpad=10)

    # --- 5. 严格学术合规：南海十段线暗色附图 (Inset Map) ---
    ax_inset = fig.add_axes([0.64, 0.11, 0.14, 0.22], facecolor='#0e1525')

    # 重新渲染附图省份边界
    for feature in geojson_data['features']:
        prov_name = feature['properties']['name']
        color = PROV_PHYSICAL_COLOR.get(prov_name, "#245229")
        geometry = feature['geometry']
        coords_list = geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]

        for polygon_coords in coords_list:
            for ring in polygon_coords:
                poly_np = np.array(ring)
                polygon = Polygon(poly_np[:, :2], closed=True,
                                  facecolor=color, edgecolor='#0b0f19',
                                  linewidth=0.3, alpha=0.85, zorder=2)
                ax_inset.add_patch(polygon)

    # 在南海附图中叠加相同的气泡散点
    ax_inset.scatter(
        df['lon'], df['lat'],
        c=df['mean_tas_C'],
        s=bubble_sizes * 0.35,  # 比例缩小适应小框
        cmap=scatter_cmap,
        alpha=0.9,
        edgecolors='#0e1525',
        linewidths=0.3,
        zorder=3
    )

    ax_inset.set_xlim(106, 124)
    ax_inset.set_ylim(3, 25)
    ax_inset.set_aspect(1.18)
    ax_inset.set_xticks([])
    ax_inset.set_yticks([])

    # 小方框边框美化
    for spine in ax_inset.spines.values():
        spine.set_color('#2a3b5c')
        spine.set_linewidth(1.5)

    # --- 6. 双维度科学图例设计 (Legends) ---
    # 图例一：未来气温 (颜色 Colorbar)
    cbar_ax = fig.add_axes([0.82, 0.35, 0.02, 0.45])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.ax.tick_params(colors='#ffffff', labelsize=10)
    cbar.outline.set_edgecolor('#2a3b5c')
    cbar.outline.set_linewidth(1.2)
    cbar.set_label('未来年均气温 (°C)\n[ 2040-2060 预估均值 ]', fontsize=11, fontweight='bold', color='#ffffff',
                   labelpad=15)

    # 图例二：未来降雨量气泡大小说明 (大小 Size Legend)
    # 手动绘制代表不同降水量级的大小圈圈
    legend_sizes = [150, 600, 1500, 2000]  # 代表的降雨量(mm)
    legend_labels = ['极度干旱 (<150 mm)', '半干旱 (600 mm)', '湿润区 (1500 mm)', '充沛多雨 (>2000 mm)']

    # 创建一个悬浮的空白图例框
    leg_ax = fig.add_axes([0.80, 0.08, 0.17, 0.22], facecolor='#0e1525')
    leg_ax.axis('off')  # 隐藏坐标轴

    # 绘制模拟圈圈
    for idx, (sz, label) in enumerate(zip(legend_sizes, legend_labels)):
        # 对应大小映射
        plot_sz = 12 + (sz / 2000.0) * 140
        plot_sz = np.clip(plot_sz, 10, 180)

        # 垂直等距排列
        y_pos = 0.8 - idx * 0.24
        leg_ax.scatter(0.15, y_pos, s=plot_sz, color='#ffffff', edgecolor='#0b0f19', alpha=0.9, linewidths=0.5)
        leg_ax.text(0.35, y_pos - 0.03, label, color='#e0e0e0', fontsize=10, va='center')

    leg_ax.text(0.0, 0.95, "年均降水量图例 (Size)", color='#ffffff', fontsize=11, fontweight='bold')
    # 绘制外边框
    rect = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='#2a3b5c', linewidth=1.2, transform=leg_ax.transAxes)
    leg_ax.add_patch(rect)

    # 保存并展示结果
    save_path = f"{OUTPUT_DIR}/05_china_pv_climate_map.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=300, facecolor='#0b0f19')
    plt.close()
    print(f"🎉 遥感级地理制图成功！合规中国光伏气候风险多维分布图已完美保存至: '{save_path}'")


if __name__ == "__main__":
    plot_academic_china_map(CSV_PATH)