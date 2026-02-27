import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
cluster_file = 'PM25_cluster_2019.csv'
output_dir = './6-4_radar'
os.makedirs(output_dir, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False

region_colors = {
    "高屏": "#D62728",
    "雲嘉南": "#FF7F0E",
    "苗中彰投": "#BCBD22",
    "北北基桃竹": "#2CA02C",
    "宜花東": "#1F77B4",
    "全台總體": "#000000"
}
target_order = ['高屏', '雲嘉南', '苗中彰投', '北北基桃竹', '宜花東']
region_map = {1: '高屏', 2: '雲嘉南', 3: '苗中彰投', 4: '北北基桃竹', 5: '宜花東'}

# 加權統計計算函數
def get_weighted_stats(df, val_col):
    weights = df['pop_c']
    values = df[val_col]
    mean = np.average(values, weights=weights)
    sd = np.sqrt(np.average((values - mean)**2, weights=weights))
    return mean, sd

# === 2. 讀取分群資料 ===
df_cluster = pd.read_csv(cluster_file)
df_cluster['ID1_CITY'] = df_cluster['ID'].astype(str).str.zfill(4)
df_cluster['Region'] = df_cluster['cluster'].map(region_map)

# === 3. 執行 2016-2019 迴圈分析 ===
years = ['2016', '2017', '2018', '2019']

for year in years:
    print(f"🚀 正在處理 {year} 年數據並生成雷達圖...")
    
    try:
        df_pop = pd.read_excel(pop_file, sheet_name=year)
    except Exception as e:
        print(f"❌ 無法讀取 {year} 年數據: {e}")
        continue

    df_pop['ID1_CITY'] = df_pop['ID1_CITY'].astype(str).str.zfill(4)
    df_merged = pd.merge(df_pop, df_cluster[['ID1_CITY', 'Region']], on='ID1_CITY', how='inner')

    # --- PART A: 統計指標計算 ---
    results = []
    radar_data_sex = []
    radar_data_age = []

    # 1. 各區域數據
    for region in target_order:
        reg_data = df_merged[df_merged['Region'] == region]
        reg_male = reg_data[reg_data['sex'] == 1]['pop_c'].sum()
        reg_female = reg_data[reg_data['sex'] == 0]['pop_c'].sum()
        
        age_mean, age_sd = get_weighted_stats(reg_data, 'age_gp')
        sex_mean, sex_sd = get_weighted_stats(reg_data, 'sex')
        
        results.append({
            "區域": region,
            "男女比 (男/女*100)": round((reg_male / reg_female) * 100, 2) if reg_female > 0 else 0,
            "性別均值(±標準差)": f"{sex_mean:.2f} (±{sex_sd:.2f})",
            "平均年齡 (±標準差)": f"{age_mean:.2f} (±{age_sd:.2f})"
        })
        radar_data_sex.append(round((reg_male / reg_female) * 100, 2))
        radar_data_age.append(age_mean)

    # 2. 全台總體
    ov_age_mean, ov_age_sd = get_weighted_stats(df_merged, 'age_gp')
    ov_sex_mean, ov_sex_sd = get_weighted_stats(df_merged, 'sex')
    overall_male = df_merged[df_merged['sex'] == 1]['pop_c'].sum()
    overall_female = df_merged[df_merged['sex'] == 0]['pop_c'].sum()

    results.append({
        "區域": "全台總體",
        "男女比 (男/女*100)": round((overall_male / overall_female) * 100, 2),
        "性別均值(±標準差)": f"{ov_sex_mean:.2f} (±{ov_sex_sd:.2f})",
        "平均年齡 (±標準差)": f"{ov_age_mean:.2f} (±{ov_age_sd:.2f})"
    })

    # 輸出 CSV
    pd.DataFrame(results).to_csv(os.path.join(output_dir, f'{year}_population_stats.csv'), index=False, encoding='utf-8-sig')

    # --- PART B: 繪製雷達圖 ---
    labels = target_order
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1] # 閉合多邊形

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(polar=True))
    
    def draw_radar(ax, data, ov_val, title, data_range):
        plot_data = data + data[:1]
        # 繪製各群組
        ax.plot(angles, plot_data, color='#1F77B4', linewidth=2, linestyle='solid', label='各群組數值')
        ax.fill(angles, plot_data, color='#1F77B4', alpha=0.25)
        # 繪製總體基準線 (圓圈)
        ov_circle = [ov_val] * (num_vars + 1)
        ax.plot(angles, ov_circle, color='#000000', linewidth=3, linestyle='--', label=f'全台總體 ({ov_val:.2f})')
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylim(data_range)
        ax.set_title(title, size=15, color='black', y=1.1, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    # 繪製性別均值雷達圖 (Range 建議 0.4 - 0.6)
    draw_radar(ax1, radar_data_sex, round((overall_male / overall_female) * 100, 2), f'{year} 年 性別結構分布對比', (90, 110))
    
    # 繪製年齡均值雷達圖 (Range 建議 1.5 - 2.5)
    draw_radar(ax2, radar_data_age, ov_age_mean, f'{year} 年 年齡結構分布對比', (1.5, 2.5))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{year}_Population_Radar_Comparison.png'), dpi=300)
    plt.close()

print(f"\n🎯 處理完成！CSV 與雷達對照圖已存放於: {output_dir}")