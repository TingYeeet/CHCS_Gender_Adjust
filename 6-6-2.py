import pandas as pd
import numpy as np
import os
import statsmodels.api as sm
import statsmodels.formula.api as smf

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
output_dir = './6-6_logistic_pairwise_age'
os.makedirs(output_dir, exist_ok=True)

# 年份清單
years = ['2016', '2017', '2018', '2019']

# === 2. 整合與準備數據 ===
all_years_list = []
for year in years:
    try:
        df_pop = pd.read_excel(pop_file, sheet_name=year)
        # 僅保留年齡層與計數
        df_pop = df_pop[['age_gp', 'pop_c']].copy()
        df_pop['Year'] = int(year)
        all_years_list.append(df_pop)
    except Exception as e:
        print(f"無法讀取 {year} 年: {e}")

df_all = pd.concat(all_years_list, ignore_index=True)

# === 3. 兩兩年度對比分析 (Pairwise MNLogit) ===
pairwise_results = []

import itertools
combinations = list(itertools.combinations(years, 2))

print(f"🚀 開始執行 {len(combinations)} 組年度兩兩對比分析 (年齡層)...")

for ref_yr, tgt_yr in combinations:
    # 篩選出要對比的兩年數據
    df_pair = df_all[df_all['Year'].isin([int(ref_yr), int(tgt_yr)])].copy()
    
    # 建立多項邏輯斯迴歸：以 age_gp=1 (青年) 為基準類別
    # 以較早年份 ref_yr 為自變項基準
    try:
        # 使用 MNLogit 需要手動處理 Dummy 與加權
        # 為方便解讀，這裡改用廣義線性模型 (GLM) 的方式分別對比 2vs1 與 3vs1
        # 或是直接使用 MNLogit 並展開結果
        
        formula = f"C(age_gp, Treatment(reference=1)) ~ C(Year, Treatment(reference={ref_yr}))"
        
        # statsmodels 的 MNLogit 對於 freq_weights 的支援較複雜
        # 這裡採用分別執行兩個二元 Logit 來模擬多項邏輯，這在流行病學中是常見做法
        for target_age in [2, 3]:
            # 建立二元子集：只看 (基準年齡1 vs 目標年齡層)
            df_sub = df_pair[df_pair['age_gp'].isin([1, target_age])].copy()
            # 將目標年齡層轉為 1，基準年齡層 1 轉為 0
            df_sub['outcome'] = (df_sub['age_gp'] == target_age).astype(int)
            
            model = smf.glm(formula=f"outcome ~ C(Year, Treatment(reference={ref_yr}))", 
                            data=df_sub, 
                            family=sm.families.Binomial(),
                            freq_weights=df_sub['pop_c'])
            res = model.fit()
            
            coeff_name = [c for c in res.params.index if f'T.{tgt_yr}' in c][0]
            
            age_label = "中年(2)" if target_age == 2 else "老年(3)"
            pairwise_results.append({
                "對比組合": f"{tgt_yr} vs {ref_yr}",
                "分析對象": f"{age_label} vs 青年(1)",
                "OR (Odds Ratio)": np.exp(res.params[coeff_name]),
                "P-value": res.pvalues[coeff_name],
                "Lower CI (95%)": np.exp(res.conf_int().loc[coeff_name, 0]),
                "Upper CI (95%)": np.exp(res.conf_int().loc[coeff_name, 1])
            })
            
        print(f"✅ 完成 {tgt_yr} vs {ref_yr} 的年齡層對比")
        
    except Exception as e:
        print(f"❌ 執行 {tgt_yr} vs {ref_yr} 時出錯: {e}")

# === 4. 輸出結果 ===
df_res = pd.DataFrame(pairwise_results)
output_path = os.path.join(output_dir, 'logistic_age_pairwise_results.csv')
df_res.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"\n🎯 分析完成！結果已儲存至：{output_path}")
# 預覽結果
print(df_res[["對比組合", "分析對象", "OR (Odds Ratio)", "P-value"]].head(10))