import os
import pandas as pd
import numpy as np
import statsmodels.api as sm

# === 1. 設定路徑與初始化 ===
region_folder = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)

# 區域映射字典
region_map = {
    '高屏': 'C1',
    '雲嘉南': 'C2',
    '苗中彰投': 'C3',
    '北北基桃竹': 'C4',
    '宜花東': 'C5'
}

# 檔案清單
disease_files = [
    "急性Rhinosinusitis_regional_adjusted.csv",
    "Allergicrhinitis_regional_adjusted.csv",
    "URI_regional_adjusted.csv",
    "Influenza_regional_adjusted.csv"
]

def run_cluster_regression(df_cluster):
    """
    針對單一 Cluster 執行多變量回歸
    Adjusted for: Year, Season
    """
    if len(df_cluster) < 10:  # 樣本數過少則跳過
        return [np.nan, np.nan, np.nan, np.nan]

    # --- 定義台灣季節 ---
    conditions = [
        (df_cluster['week'] >= 9) & (df_cluster['week'] <= 22),   # 春
        (df_cluster['week'] >= 23) & (df_cluster['week'] <= 35),  # 夏
        (df_cluster['week'] >= 36) & (df_cluster['week'] <= 48),  # 秋
        (df_cluster['week'] >= 49) | (df_cluster['week'] <= 8)    # 冬
    ]
    choices = ['Spring', 'Summer', 'Autumn', 'Winter']
    df_cluster['season'] = np.select(conditions, choices, default='Winter')

    # --- 準備回歸模型 ---
    # 建立 Year 與 Season 的虛擬變數
    df_reg = pd.get_dummies(df_cluster, columns=['year', 'season'], drop_first=True)
    
    # 動態獲取校正項欄位
    adjust_cols = [c for c in df_reg.columns if 'year_' in c or 'season_' in c]
    X_cols = ['pm2.5'] + adjust_cols
    
    y = df_reg['sex_corrected_incidence']
    X = df_reg[X_cols]
    X = sm.add_constant(X)

    try:
        model = sm.OLS(y, X.astype(float)).fit()
        beta = model.params['pm2.5']
        p_val = model.pvalues['pm2.5']
        conf = model.conf_int().loc['pm2.5']
        return [round(beta, 4), f"[{conf[0]:.3f}, {conf[1]:.3f}]", f"{p_val:.4e}", df_cluster['pm2.5'].mean()]
    except:
        return [np.nan, np.nan, np.nan, df_cluster['pm2.5'].mean()]

# === 2. 讀取並彙總所有疾病資料 ===
print("📊 正在讀取並合併疾病資料...")
all_dfs = []
for file in disease_files:
    path = os.path.join(region_folder, file)
    if os.path.exists(path):
        temp_df = pd.read_csv(path)
        all_dfs.append(temp_df)

if not all_dfs:
    print("❌ 找不到任何資料檔案，請檢查路徑。")
    exit()

full_df = pd.concat(all_dfs, ignore_index=True)
full_df['Cluster'] = full_df['Region'].map(region_map)
full_df = full_df.dropna(subset=['Cluster', 'pm2.5', 'sex_corrected_incidence'])

# === 3. 按 Cluster 執行回歸 ===
cluster_results = []
clusters = ['C1', 'C2', 'C3', 'C4', 'C5']

print("🚀 正在執行分區回歸分析...")
for c in clusters:
    df_c = full_df[full_df['Cluster'] == c].copy()
    
    if not df_c.empty:
        beta, ci, pval, mean_pm = run_cluster_regression(df_c)
        cluster_results.append({
            "Cluster": c,
            "Mean PM2.5 (µg/m³)": round(mean_pm, 2),
            "Adjusted β": beta,
            "95% CI": ci,
            "P value": pval
        })
    else:
        cluster_results.append({
            "Cluster": c,
            "Mean PM2.5 (µg/m³)": "-",
            "Adjusted β": "-",
            "95% CI": "-",
            "P value": "-"
        })

# === 4. 輸出結果 ===
final_table = pd.DataFrame(cluster_results)
output_path = os.path.join(output_folder, "Table3.csv")
final_table.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"\n✨ 分析完成！輸出檔案：{output_path}")
print("-" * 30)
print(final_table.to_string(index=False))