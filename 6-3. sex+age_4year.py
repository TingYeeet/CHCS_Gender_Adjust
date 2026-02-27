import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
cluster_file = 'PM25_cluster_2019.csv'
output_dir = './6-3_plot_diff'
os.makedirs(output_dir, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False

region_colors = {
    "高屏": "#D62728",
    "雲嘉南": "#FF7F0E",
    "苗中彰投": "#BCBD22",
    "北北基桃竹": "#2CA02C",
    "宜花東": "#1F77B4"
}
target_order = list(region_colors.keys())
region_map = {1: '高屏', 2: '雲嘉南', 3: '苗中彰投', 4: '北北基桃竹', 5: '宜花東'}

# 加權統計計算函數 (可用於年齡或性別)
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
all_years_cv_data = [] # 用於記錄每年 CV

for year in years:
    print(f"🚀 正在處理 {year} 年數據...")
    
    try:
        df_pop = pd.read_excel(pop_file, sheet_name=year)
    except Exception as e:
        print(f"❌ 無法讀取 {year} 年數據: {e}")
        continue

    df_pop['ID1_CITY'] = df_pop['ID1_CITY'].astype(str).str.zfill(4)
    df_merged = pd.merge(df_pop, df_cluster[['ID1_CITY', 'Region']], on='ID1_CITY', how='inner')

    # --- PART A: 統計報表生成 ---
    results = []
    
    # 建立年齡層交叉表
    age_group_counts = df_merged.groupby(['Region', 'age_gp'])['pop_c'].sum().unstack(fill_value=0)
    for col in [1, 2, 3]:
        if col not in age_group_counts.columns: age_group_counts[col] = 0
    age_group_counts = age_group_counts[[1, 2, 3]]
    age_group_counts.columns = ['青年人數', '中年人數', '老年人數']

    # 1. 各區域數據統計
    region_metrics = {}
    for region in target_order:
        reg_data = df_merged[df_merged['Region'] == region]
        reg_male = reg_data[reg_data['sex'] == 1]['pop_c'].sum()
        reg_female = reg_data[reg_data['sex'] == 0]['pop_c'].sum()
        reg_total = reg_male + reg_female
        
        age_mean, age_sd = get_weighted_stats(reg_data, 'age_gp')
        sex_mean, sex_sd = get_weighted_stats(reg_data, 'sex')
        
        metrics = {
            "區域": region,
            "總人數": int(reg_total),
            "男性人數": int(reg_male),
            "女性人數": int(reg_female),
            "男女比 (男/女*100)": round((reg_male / reg_female) * 100, 2) if reg_female > 0 else 0,
            "性別均值(±標準差)": f"{sex_mean:.2f} (±{sex_sd:.2f})",
            "青年人數": int(age_group_counts.loc[region, '青年人數']),
            "中年人數": int(age_group_counts.loc[region, '中年人數']),
            "老年人數": int(age_group_counts.loc[region, '老年人數']),
            "平均年齡 (±標準差)": f"{age_mean:.2f} (±{age_sd:.2f})",
            "raw_sex_mean": sex_mean,
            "raw_age_mean": age_mean
        }
        results.append(metrics)
        region_metrics[region] = metrics

    # 2. 全台總體統計
    overall_male = df_merged[df_merged['sex'] == 1]['pop_c'].sum()
    overall_female = df_merged[df_merged['sex'] == 0]['pop_c'].sum()
    overall_total = overall_male + overall_female
    ov_age_mean, ov_age_sd = get_weighted_stats(df_merged, 'age_gp')
    ov_sex_mean, ov_sex_sd = get_weighted_stats(df_merged, 'sex')

    results.append({
        "區域": "全台總體",
        "總人數": int(overall_total),
        "男性人數": int(overall_male),
        "女性人數": int(overall_female),
        "男女比 (男/女*100)": round((overall_male / overall_female) * 100, 2) if overall_female > 0 else 0,
        "性別均值(±標準差)": f"{ov_sex_mean:.2f} (±{ov_sex_sd:.2f})",
        "青年人數": int(df_merged[df_merged['age_gp'] == 1]['pop_c'].sum()),
        "中年人數": int(df_merged[df_merged['age_gp'] == 2]['pop_c'].sum()),
        "老年人數": int(df_merged[df_merged['age_gp'] == 3]['pop_c'].sum()),
        "平均年齡 (±標準差)": f"{ov_age_mean:.2f} (±{ov_age_sd:.2f})",
        "raw_sex_mean": ov_sex_mean,
        "raw_age_mean": ov_age_mean
    })

    # 輸出統計 CSV
    df_final = pd.DataFrame(results)
    df_final.drop(columns=['raw_sex_mean', 'raw_age_mean']).to_csv(
        os.path.join(output_dir, f'{year}_region_population_stats.csv'), index=False, encoding='utf-8-sig'
    )

    # --- PART B: 計算變異係數 (CV) 用於繪圖 ---
    # CV = (C1~C5 的標準差) / Overall 平均值
    sex_means = [m['raw_sex_mean'] for k, m in region_metrics.items()]
    age_means = [m['raw_age_mean'] for k, m in region_metrics.items()]
    
    cv_sex = (np.std(sex_means) / ov_sex_mean) * 100
    cv_age = (np.std(age_means) / ov_age_mean) * 100
    
    all_years_cv_data.append({
        "Year": year,
        "Sex_CV": cv_sex,
        "Age_CV": cv_age
    })

# === 4. 繪製變異係數趨勢圖 ===
df_cv = pd.DataFrame(all_years_cv_data)

plt.figure(figsize=(10, 6))
plt.plot(df_cv['Year'], df_cv['Sex_CV'], marker='o', label='性別分布變異係數 (Sex CV%)', linewidth=2.5, color='#1F77B4')
plt.plot(df_cv['Year'], df_cv['Age_CV'], marker='s', label='年齡分布變異係數 (Age CV%)', linewidth=2.5, color='#D62728')

plt.title('2016-2019 各群組人口結構相對於總體之穩定性分析 (CV%)', fontsize=14, fontweight='bold')
plt.xlabel('年份')
plt.ylabel('變異係數 (%)')
plt.ylim(0, max(df_cv['Sex_CV'].max(), df_cv['Age_CV'].max()) * 1.5) # 動態縮放 Y 軸
plt.grid(True, linestyle='--', alpha=0.7)

# 標註數值
for i, row in df_cv.iterrows():
    plt.text(i, row['Sex_CV'] + 0.1, f"{row['Sex_CV']:.2f}%", ha='center', color='#1F77B4', fontweight='bold')
    plt.text(i, row['Age_CV'] + 0.1, f"{row['Age_CV']:.2f}%", ha='center', color='#D62728', fontweight='bold')

plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Population_Stability_CV_Trend.png'), dpi=300)

print(f"\n🎯 處理完成！CSV 與穩定性趨勢圖已存放於: {output_dir}")