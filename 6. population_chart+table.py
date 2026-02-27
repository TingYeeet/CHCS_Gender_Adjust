import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
cluster_file = 'PM25_cluster_2019.csv'
base_output_dir = './6_population_analysis_annual'
os.makedirs(base_output_dir, exist_ok=True)

# 繪圖與地圖設定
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

# 加權平均年齡計算函數
def get_weighted_mean_sd(df):
    weights = df['pop_c']
    values = df['age_gp']
    mean = np.average(values, weights=weights)
    sd = np.sqrt(np.average((values - mean)**2, weights=weights))
    return mean, sd

# === 2. 讀取分群資料 (共用基準) ===
df_cluster = pd.read_csv(cluster_file)
df_cluster['ID1_CITY'] = df_cluster['ID'].astype(str).str.zfill(4)
df_cluster['Region'] = df_cluster['cluster'].map(region_map)

# === 3. 執行 2016-2019 迴圈分析 ===
years = ['2016', '2017', '2018', '2019']

for year in years:
    print(f"🚀 正在處理 {year} 年數據...")
    
    # 建立該年度的輸出目錄
    year_output_dir = os.path.join(base_output_dir, year)
    os.makedirs(year_output_dir, exist_ok=True)

    # 讀取該年度的 Excel Sheet
    try:
        df_pop = pd.read_excel(pop_file, sheet_name=year)
    except Exception as e:
        print(f"❌ 無法讀取 {year} 年的數據標籤，跳過該年度。錯誤: {e}")
        continue

    df_pop['ID1_CITY'] = df_pop['ID1_CITY'].astype(str).str.zfill(4)

    # 合併人口與區域分群
    df_merged = pd.merge(df_pop, df_cluster[['ID1_CITY', 'Region']], on='ID1_CITY', how='inner')

    # --- PART A: 統計報表生成 ---
    results = []
    
    # 建立統計交叉表
    age_group_counts = df_merged.groupby(['Region', 'age_gp'])['pop_c'].sum().unstack(fill_value=0)
    # 確保欄位完整 (預防某些年份某些區域缺年齡層)
    for col in [1, 2, 3]:
        if col not in age_group_counts.columns: age_group_counts[col] = 0
    age_group_counts = age_group_counts[[1, 2, 3]]
    age_group_counts.columns = ['青年人數', '中年人數', '老年人數']
    
    sex_counts = df_merged.groupby(['Region', 'sex'])['pop_c'].sum().unstack(fill_value=0)
    for col in [0, 1]:
        if col not in sex_counts.columns: sex_counts[col] = 0

    # 1. 各區域數據統計
    for region in target_order:
        reg_data = df_merged[df_merged['Region'] == region]
        reg_male = sex_counts.loc[region, 1]
        reg_female = sex_counts.loc[region, 0]
        reg_total = reg_male + reg_female
        mean, sd = get_weighted_mean_sd(reg_data)
        
        results.append({
            "區域": region,
            "總人數": int(reg_total),
            "男性人數": int(reg_male),
            "女性人數": int(reg_female),
            "男女比 (男/女*100)": round((reg_male / reg_female) * 100, 2) if reg_female > 0 else 0,
            "青年人數": int(age_group_counts.loc[region, '青年人數']),
            "中年人數": int(age_group_counts.loc[region, '中年人數']),
            "老年人數": int(age_group_counts.loc[region, '老年人數']),
            "平均年齡 (±標準差)": f"{mean:.2f} (±{sd:.2f})"
        })

    # 2. 全台總體統計
    overall_total = df_merged['pop_c'].sum()
    overall_male = df_merged[df_merged['sex'] == 1]['pop_c'].sum()
    overall_female = df_merged[df_merged['sex'] == 0]['pop_c'].sum()
    overall_mean, overall_sd = get_weighted_mean_sd(df_merged)

    results.append({
        "區域": "全台總體",
        "總人數": int(overall_total),
        "男性人數": int(overall_male),
        "女性人數": int(overall_female),
        "男女比 (男/女*100)": round((overall_male / overall_female) * 100, 2) if overall_female > 0 else 0,
        "青年人數": int(df_merged[df_merged['age_gp'] == 1]['pop_c'].sum()),
        "中年人數": int(df_merged[df_merged['age_gp'] == 2]['pop_c'].sum()),
        "老年人數": int(df_merged[df_merged['age_gp'] == 3]['pop_c'].sum()),
        "平均年齡 (±標準差)": f"{overall_mean:.2f} (±{overall_sd:.2f})"
    })

    # 輸出統計 CSV
    df_final = pd.DataFrame(results)
    df_final.to_csv(os.path.join(year_output_dir, f'{year}_region_population_stats.csv'), index=False, encoding='utf-8-sig')

    # --- PART B: 繪圖製作 ---
    
    # 圖 1: 各區域總人口長條圖
    region_total_sum = df_merged.groupby('Region')['pop_c'].sum().reindex(target_order)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=region_total_sum.index, y=region_total_sum.values, palette=region_colors, order=target_order)
    plt.title(f'{year}年各區域在保人數(抽樣)', fontsize=16, fontweight='bold')
    plt.ylabel('人數')
    for i, val in enumerate(region_total_sum):
        plt.text(i, val, f'{int(val):,}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(year_output_dir, '1_region_total_pop.png'), dpi=300)
    plt.close()

    # 圖 2: 各區域年齡層人口結構堆疊圖
    age_pivot = df_merged.groupby(['Region', 'age_gp'])['pop_c'].sum().unstack(fill_value=0).reindex(target_order)
    age_pct_pivot = age_pivot.div(age_pivot.sum(axis=1), axis=0) * 100

    ax_age = age_pivot.plot(kind='bar', stacked=True, figsize=(12, 7), colormap='viridis', edgecolor='white', width=0.7)
    plt.title(f'{year}年各區域年齡組別人口結構', fontsize=16, fontweight='bold')
    plt.xticks(rotation=0)
    plt.ylabel('總人數')
    
    for i, region in enumerate(target_order):
        cum_height = 0
        for age_col in age_pivot.columns:
            height = age_pivot.loc[region, age_col]
            pct = age_pct_pivot.loc[region, age_col]
            if pct > 3:
                plt.text(i, cum_height + height/2, f'{pct:.1f}%', ha='center', va='center', color='white', fontsize=8, fontweight='bold')
            cum_height += height
    plt.tight_layout()
    plt.savefig(os.path.join(year_output_dir, '2_region_age_stacked.png'), dpi=300)
    plt.close()

    # 圖 3: 各區域性別人口對比
    sex_label_map = {0: '女性', 1: '男性'}
    df_merged['sex_label'] = df_merged['sex'].map(sex_label_map)
    region_sex_data = df_merged.groupby(['Region', 'sex_label'])['pop_c'].sum().reset_index()
    region_sex_data = region_sex_data.merge(region_total_sum.rename('total_pop'), left_on='Region', right_index=True)
    region_sex_data['pct'] = (region_sex_data['pop_c'] / region_sex_data['total_pop']) * 100

    plt.figure(figsize=(12, 6))
    ax_sex = sns.barplot(data=region_sex_data, x='Region', y='pop_c', hue='sex_label', palette=['#DD8452', '#4C72B0'], order=target_order)
    plt.title(f'{year}年各區域性別人口分佈', fontsize=16, fontweight='bold')
    plt.ylabel('人數')
    plt.ylim(0, 450000)
    
    for i, container in enumerate(ax_sex.containers):
        sex_type = '男性' if i == 0 else '女性' # 注意順序視 hue 排序而定
        # 修正標籤對應邏輯
        current_labels = []
        for reg in target_order:
            row = region_sex_data[(region_sex_data['Region']==reg) & (region_sex_data['sex_label']==ax_sex.get_legend_handles_labels()[1][i])]
            if not row.empty:
                current_labels.append(f"{int(row['pop_c'].values[0]):,}\n({row['pct'].values[0]:.1f}%)")
            else:
                current_labels.append("")
        ax_sex.bar_label(container, labels=current_labels, padding=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(year_output_dir, '3_region_sex_distribution.png'), dpi=300)
    plt.close()

print(f"\n🎯 所有年度 (2016-2019) 處理完成！結果存放於: {base_output_dir}")