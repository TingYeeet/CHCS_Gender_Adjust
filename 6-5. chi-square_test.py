import pandas as pd
import numpy as np
import os
from scipy import stats

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
cluster_file = 'PM25_cluster_2019.csv'
output_dir = './6-5_chi_square_test'
os.makedirs(output_dir, exist_ok=True)

region_map = {1: '高屏', 2: '雲嘉南', 3: '苗中彰投', 4: '北北基桃竹', 5: '宜花東'}
target_order = ['高屏', '雲嘉南', '苗中彰投', '北北基桃竹', '宜花東']

# === 2. 讀取分群資料 ===
df_cluster = pd.read_csv(cluster_file)
df_cluster['ID1_CITY'] = df_cluster['ID'].astype(str).str.zfill(4)
df_cluster['Region'] = df_cluster['cluster'].map(region_map)

# === 3. 執行 2016-2019 迴圈分析 ===
years = ['2016', '2017', '2018', '2019']

for year in years:
    print(f"🚀 正在處理 {year} 年數據並執行卡方檢定與效應量計算...")
    
    try:
        df_pop = pd.read_excel(pop_file, sheet_name=year)
    except Exception as e:
        print(f"❌ 無法讀取 {year} 年數據: {e}")
        continue

    df_pop['ID1_CITY'] = df_pop['ID1_CITY'].astype(str).str.zfill(4)
    df_merged = pd.merge(df_pop, df_cluster[['ID1_CITY', 'Region']], on='ID1_CITY', how='inner')

    # --- PART A: 建立列聯表 (Contingency Table) ---
    contingency_table = df_merged.groupby(['Region', 'sex'])['pop_c'].sum().unstack(fill_value=0)
    contingency_table = contingency_table.reindex(target_order)

    # --- PART B: 執行卡方檢定 ---
    chi2, p, dof, expected = stats.chi2_contingency(contingency_table)

    # --- PART C: 計算 Cramer's V (效應量) ---
    # 公式: V = sqrt(chi2 / (n * (min(cols, rows) - 1)))
    n = contingency_table.sum().sum()  # 總樣本數
    min_dim = min(contingency_table.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim))

    # --- PART D: 整理結果並輸出 ---
    results = []
    for region in target_order:
        male_pop = contingency_table.loc[region, 1]
        female_pop = contingency_table.loc[region, 0]
        total_pop = male_pop + female_pop
        
        results.append({
            "年份": year,
            "區域": region,
            "男性人數": int(male_pop),
            "女性人數": int(female_pop),
            "總人數": int(total_pop),
            "男女比 (男/女*100)": round((male_pop / female_pop) * 100, 2) if female_pop > 0 else 0,
            "卡方統計量 (Chi2)": round(chi2, 4),
            "自由度 (df)": dof,
            "P-value": f"{p:.4e}",
            "效應量 (Cramer's V)": round(cramers_v, 6)
        })

    # 輸出 CSV
    output_df = pd.DataFrame(results)
    output_df.to_csv(os.path.join(output_dir, f'{year}_sex_chi_square_results.csv'), index=False, encoding='utf-8-sig')
    
    print(f"  📊 {year} 檢定結果: Chi2={chi2:.2f}, V={cramers_v:.6f}, p-value={p:.4e}")

print(f"\n🎯 處理完成！結果已存放於: {output_dir}")