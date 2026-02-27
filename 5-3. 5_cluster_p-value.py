import os
import pandas as pd
import numpy as np
from scipy import stats

# === 1. 設定路徑與初始化 ===
region_folder = "./3-2_gender_adjust+pm25_region"
output_folder = "./5_statistic"
os.makedirs(output_folder, exist_ok=True)

def calculate_stats(df, x_col, y_col, disease_name, cluster_name):
    """計算相關係數、95% CI、p值、R2 與樣本數"""
    df_clean = df.dropna(subset=[x_col, y_col])
    n = len(df_clean)
    
    if n < 3:
        return [disease_name, cluster_name, np.nan, np.nan, np.nan, np.nan, n]

    # 計算 Pearson 相關係數與 p-value
    r, p_val = stats.pearsonr(df_clean[x_col], df_clean[y_col])
    
    # 計算 95% CI
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    z_low, z_high = z - 1.96 * se, z + 1.96 * se
    ci_low, ci_high = np.tanh(z_low), np.tanh(z_high)
    ci_str = f"[{ci_low:.3f}, {ci_high:.3f}]"
    
    # 計算 R-squared
    r2 = r ** 2
    
    # 回傳結果列
    return [disease_name, cluster_name, round(r, 4), ci_str, f"{p_val:.4e}", round(r2, 4), n]

# === 2. 執行計算 ===
results = []
files = [f for f in os.listdir(region_folder) if f.endswith('.csv')]

print(f"正在分析各疾病之相關性（包含整體與分群數據）...")

for file in files:
    disease_name = file.replace("_regional_adjusted.csv", "")
    df = pd.read_csv(os.path.join(region_folder, file))

    if 'year' in df.columns:
        df = df[df['year'] == 2019]
    
    # --- A. 計算整體數據 (不分群) ---
    # 使用整份 df 進行計算
    overall_row = calculate_stats(df, "pm2.5", "sex_corrected_incidence", disease_name, "Overall (全台總體)")
    results.append(overall_row)

    # --- B. 按群組 (Region) 分開計算 ---
    if 'Region' in df.columns:
        for cluster_name, group_df in df.groupby('Region'):
            stats_row = calculate_stats(group_df, "pm2.5", "sex_corrected_incidence", disease_name, cluster_name)
            results.append(stats_row)
    else:
        print(f"⚠️ 警告: {file} 缺少 'Region' 欄位，僅計算 Overall。")

# 轉換為 DataFrame
res_df = pd.DataFrame(results, columns=["疾病名稱", "群組", "相關係數(r)", "95% CI", "p值", "R²", "樣本數"])

# 排序邏輯：先按疾病名稱排，再按群組排（確保 Overall 通常在該疾病的第一筆或最後一筆，依字母排序）
res_df = res_df.sort_values(by=["疾病名稱", "群組"], ascending=[True, True])

# 儲存結果
output_path = os.path.join(output_folder, "cluster_and_overall_stats.csv")
res_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"✅ 統計分析完成！結果已儲存至：{output_path}")

# --- 預覽結果 ---
print("\n結果預覽 (前 12 筆)：")
print(res_df.head(12))