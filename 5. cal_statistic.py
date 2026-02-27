import os
import pandas as pd
import numpy as np
from scipy import stats

# === 1. 設定路徑與初始化 ===
town_folder = "./3-1_gender_adjust+pm25_town"
region_folder = "./3-2_gender_adjust+pm25_region"
output_folder = "./5_statistic"
os.makedirs(output_folder, exist_ok=True)

def calculate_stats(df, x_col, y_col, disease_name):
    """計算相關係數、95% CI、p值、R2 與樣本數"""
    df_clean = df.dropna(subset=[x_col, y_col])
    n = len(df_clean)
    
    if n < 3:
        return [disease_name, np.nan, np.nan, np.nan, np.nan, n]

    # 計算 Pearson 相關係數與 p-value
    r, p_val = stats.pearsonr(df_clean[x_col], df_clean[y_col])
    
    # 計算 95% CI (使用 Fisher's z-transformation)
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    z_low, z_high = z - 1.96 * se, z + 1.96 * se
    ci_low, ci_high = np.tanh(z_low), np.tanh(z_high)
    ci_str = f"[{ci_low:.3f}, {ci_high:.3f}]"
    
    # 計算 R-squared
    r2 = r ** 2
    
    return [disease_name, round(r, 4), ci_str, f"{p_val:.4e}", round(r2, 4), n]

# 定義分析任務
tasks = [
    {"folder": town_folder, "y_col": "raw_incidence", "name": "town_raw_stats.csv"},
    {"folder": town_folder, "y_col": "sex_corrected_incidence", "name": "town_sex_adjusted_stats.csv"},
    {"folder": region_folder, "y_col": "raw_incidence", "name": "region_raw_stats.csv"},
    {"folder": region_folder, "y_col": "sex_corrected_incidence", "name": "region_sex_adjusted_stats.csv"}
]

# === 2. 執行計算 ===
for task in tasks:
    results = []
    print(f"正在分析: {task['name']}...")
    
    # 遍歷資料夾中的所有疾病 CSV
    files = [f for f in os.listdir(task['folder']) if f.endswith('.csv')]
    
    for file in files:
        disease_name = file.replace("_adjusted.csv", "").replace("_regional_adjusted.csv", "")
        df = pd.read_csv(os.path.join(task['folder'], file))
        
        # 統一處理 pm2.5 欄位名稱 (小寫)
        stats_row = calculate_stats(df, "pm2.5", task['y_col'], disease_name)
        results.append(stats_row)
    
    # 轉換為 DataFrame 並儲存
    res_df = pd.DataFrame(results, columns=["疾病名稱", "相關係數(r)", "95% CI", "p值", "R²", "樣本數"])
    res_df = res_df.sort_values(by="相關係數(r)", ascending=False)
    
    output_path = os.path.join(output_folder, task['name'])
    res_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"✅ 已儲存：{output_path}")

print("\n🎯 統計分析完成！四個檔案已輸出至 ./5_statistic 資料夾。")