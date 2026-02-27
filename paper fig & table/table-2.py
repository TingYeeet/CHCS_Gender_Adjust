# Adjust: 根據季節、年份的迴歸結果校正，性別校正使用校正後的就診率(table2敘述提及，可改回不使用性別校正)
# Beta: 假設季節、年份都一樣的情況下，單看PM2.5每上升1 µg/m³，就醫人數會上升多少人
# 計算方式: 多變數迴歸
# Incidence = B0 + Bpm25 x PM2.5 + B2 x Year + B3 x Season + 殘差，其中Bpm25為表格中的Adjust B
# SE: Adjusted β 的誤差範圍
# R²: 模型對於變數的解釋能力，Adjust表示加入季節、年份校正若對預測無幫助，會使R²下降

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm

# === 1. 設定路徑與初始化 ===
region_folder = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)

# 檔案與 Outcome 名稱映射
disease_mapping = {
    "急性Rhinosinusitis_regional_adjusted.csv": "Acute sinusitis",
    "Allergicrhinitis_regional_adjusted.csv": "Allergic rhinitis",
    "URI_regional_adjusted.csv": "Upper respiratory infection (URI)",
    "Influenza_regional_adjusted.csv": "Influenza"
}

def preprocess_and_calculate(df_list, outcome_name):
    """
    執行多變量線性迴歸
    Adjusted for: Year, Season (Age/Sex handled by sex_corrected_incidence)
    """
    # 合併數據 (如果是 Pooled 分析會傳入多個 DF)
    df = pd.concat(df_list, ignore_index=True) if isinstance(df_list, list) else df_list
    
    # 清理缺失值
    df = df.dropna(subset=['pm2.5', 'sex_corrected_incidence', 'year', 'week'])

    # --- 定義台灣季節 (週數對應) ---
    # 春 3-5 (W9-22), 夏 6-8 (W23-35), 秋 9-11 (W36-48), 冬 12-2 (W49-8)
    conditions = [
        (df['week'] >= 9) & (df['week'] <= 22),   # Spring
        (df['week'] >= 23) & (df['week'] <= 35),  # Summer
        (df['week'] >= 36) & (df['week'] <= 48),  # Autumn
        (df['week'] >= 49) | (df['week'] <= 8)    # Winter
    ]
    choices = ['Spring', 'Summer', 'Autumn', 'Winter']
    df['season'] = np.select(conditions, choices, default='Winter')

    # --- 建立迴歸模型 ---
    # 將 Year 與 Season 轉為 Dummy variables (類別校正)
    # drop_first=True 用於避免共線性陷阱
    df_reg = pd.get_dummies(df, columns=['year', 'season'], drop_first=True)
    
    # 找出所有的校正項欄位名稱
    adjust_cols = [c for c in df_reg.columns if 'year_' in c or 'season_' in c]
    X_cols = ['pm2.5'] + adjust_cols
    
    y = df_reg['sex_corrected_incidence']
    X = df_reg[X_cols]
    X = sm.add_constant(X) # 加入截距項 (Intercept)

    # 執行 OLS 迴歸
    try:
        model = sm.OLS(y, X.astype(float)).fit()
        
        # 提取結果
        beta = model.params['pm2.5']
        se = model.bse['pm2.5']
        p_val = model.pvalues['pm2.5']
        conf = model.conf_int().loc['pm2.5']
        adj_r2 = model.rsquared_adj
        
        return [
            outcome_name,
            round(beta, 4),
            round(se, 4),
            f"[{conf[0]:.3f}, {conf[1]:.3f}]",
            round(adj_r2, 4),
            f"{p_val:.4e}"
        ]
    except Exception as e:
        print(f"計算 {outcome_name} 時出錯: {e}")
        return [outcome_name, np.nan, np.nan, np.nan, np.nan, np.nan]

# === 2. 執行計算 ===
results = []
pooled_dfs = []

print("🚀 開始執行 Multivariable Linear Regression 分析...")

# A. 處理個別疾病
for filename, outcome_name in disease_mapping.items():
    path = os.path.join(region_folder, filename)
    if os.path.exists(path):
        df = pd.read_csv(path)
        pooled_dfs.append(df) # 收集用於 Pooled 分析
        
        res = preprocess_and_calculate(df, outcome_name)
        results.append(res)
        print(f"✅ 完成: {outcome_name}")
    else:
        print(f"❌ 找不到檔案: {filename}")

# B. 處理 Overall Pooled
if pooled_dfs:
    print("🔄 正在計算 Overall Pooled 數據...")
    res_pooled = preprocess_and_calculate(pooled_dfs, "Overall upper airway diseases (pooled)")
    results.insert(0, res_pooled)

# === 3. 儲存結果 ===
columns = ["Outcome", "Adjusted β (per 1 µg/m³)", "SE", "95% CI", "Adjusted R²", "P value"]
final_df = pd.DataFrame(results, columns=columns)

output_path = os.path.join(output_folder, "Table2.csv")
final_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"\n✨ 分析完成！結果已儲存至: {output_path}")
print("-" * 30)
print(final_df.to_string(index=False))