import pandas as pd
import numpy as np
import os
import statsmodels.api as sm
import statsmodels.formula.api as smf

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
cluster_file = 'PM25_cluster_2019.csv'
output_dir = './6-6_logistic_pairwise'
os.makedirs(output_dir, exist_ok=True)

# 年份清單
years = ['2016', '2017', '2018', '2019']

# === 2. 整合與準備數據 ===
# 這裡我們只需要年份和性別數據，不考慮區域 (不加入 Region 到公式中)
all_years_list = []
for year in years:
    try:
        df_pop = pd.read_excel(pop_file, sheet_name=year)
        # 僅保留必要欄位以節省記憶體
        df_pop = df_pop[['sex', 'pop_c']].copy()
        df_pop['Year'] = int(year)
        all_years_list.append(df_pop)
    except Exception as e:
        print(f"無法讀取 {year} 年: {e}")

df_all = pd.concat(all_years_list, ignore_index=True)

# === 3. 兩兩年度對比分析 (Pairwise Analysis) ===
pairwise_results = []

# 生成兩兩組合：(2016, 2017), (2016, 2018), (2016, 2019), (2017, 2018), (2017, 2019), (2018, 2019)
import itertools
combinations = list(itertools.combinations(years, 2))

print(f"🚀 開始執行 {len(combinations)} 組年度兩兩對比分析...")

for ref_yr, tgt_yr in combinations:
    # 篩選出要對比的兩年數據
    df_pair = df_all[df_all['Year'].isin([int(ref_yr), int(tgt_yr)])].copy()
    
    # 建立模型：sex ~ Year (Year 視為類別變項)
    # 以較早的年份 ref_yr 作為基準 (Reference)
    formula = f"sex ~ C(Year, Treatment(reference={ref_yr}))"
    
    try:
        model = smf.glm(formula=formula, 
                        data=df_pair, 
                        family=sm.families.Binomial(),
                        freq_weights=df_pair['pop_c'])
        res = model.fit()
        
        # 提取目標年度 (tgt_yr) 的係數
        # 係數名稱會類似 "C(Year, Treatment(reference=2016))[T.2017]"
        coeff_name = [c for c in res.params.index if f'T.{tgt_yr}' in c][0]
        
        pairwise_results.append({
            "對比組合": f"{tgt_yr} vs {ref_yr}",
            "基準年份 (Ref)": ref_yr,
            "比較年份 (Target)": tgt_yr,
            "Coeff (Logit)": res.params[coeff_name],
            "P-value": res.pvalues[coeff_name],
            "OR (Odds Ratio)": np.exp(res.params[coeff_name]),
            "Lower CI (95%)": np.exp(res.conf_int().loc[coeff_name, 0]),
            "Upper CI (95%)": np.exp(res.conf_int().loc[coeff_name, 1])
        })
        print(f"✅ 完成 {tgt_yr} vs {ref_yr}")
        
    except Exception as e:
        print(f"❌ 執行 {tgt_yr} vs {ref_yr} 時出錯: {e}")

# === 4. 輸出結果 ===
df_res = pd.DataFrame(pairwise_results)
output_path = os.path.join(output_dir, 'logistic_pairwise_years.csv')
df_res.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"\n🎯 分析完成！結果已儲存至：{output_path}")
print(df_res[["對比組合", "OR (Odds Ratio)", "P-value"]])