import os
import pandas as pd
import numpy as np
import statsmodels.api as sm

# === 1. 設定路徑與初始化 ===
region_folder = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)

# 區域映射
region_map = {'高屏':'C1', '雲嘉南':'C2', '苗中彰投':'C3', '北北基桃竹':'C4', '宜花東':'C5'}
clusters = ['C1', 'C2', 'C3', 'C4', 'C5']

# 檔案與 欄位名稱 映射
disease_mapping = {
    "急性Rhinosinusitis_regional_adjusted.csv": "Sinusitis β",
    "Allergicrhinitis_regional_adjusted.csv": "Allergic rhinitis β",
    "URI_regional_adjusted.csv": "URI β",
    "Influenza_regional_adjusted.csv": "Influenza β"
}

def calculate_beta_only(df):
    """
    執行多變量線性迴歸並僅回傳 Adjusted Beta
    """
    # 清理缺失值
    df = df.dropna(subset=['pm2.5', 'sex_corrected_incidence', 'year', 'week'])
    if len(df) < 10: return np.nan

    # --- 定義台灣季節 ---
    conditions = [
        (df['week'] >= 9) & (df['week'] <= 22),   # Spring
        (df['week'] >= 23) & (df['week'] <= 35),  # Summer
        (df['week'] >= 36) & (df['week'] <= 48),  # Autumn
        (df['week'] >= 49) | (df['week'] <= 8)    # Winter
    ]
    choices = ['Spring', 'Summer', 'Autumn', 'Winter']
    df['season'] = np.select(conditions, choices, default='Winter')

    # --- 建立迴歸模型 ---
    try:
        df_reg = pd.get_dummies(df, columns=['year', 'season'], drop_first=True)
        adjust_cols = [c for c in df_reg.columns if 'year_' in c or 'season_' in c]
        X_cols = ['pm2.5'] + adjust_cols
        
        y = df_reg['sex_corrected_incidence']
        X = df_reg[X_cols]
        X = sm.add_constant(X)
        
        model = sm.OLS(y, X.astype(float)).fit()
        return round(model.params['pm2.5'], 4)
    except:
        return np.nan

# === 2. 執行矩陣計算 ===
# 初始化結果字典：{Cluster: {DiseaseCol: Value}}
matrix_data = {c: {"Cluster": c} for c in clusters}

print("🚀 開始執行 Cluster-specific 迴歸分析...")

for filename, col_name in disease_mapping.items():
    path = os.path.join(region_folder, filename)
    if os.path.exists(path):
        print(f"正在處理: {col_name}")
        full_df = pd.read_csv(path)
        full_df['Cluster'] = full_df['Region'].map(region_map)
        
        for c_name in clusters:
            cluster_df = full_df[full_df['Cluster'] == c_name].copy()
            beta = calculate_beta_only(cluster_df)
            matrix_data[c_name][col_name] = beta
    else:
        print(f"❌ 找不到檔案: {filename}")
        for c_name in clusters:
            matrix_data[c_name][col_name] = np.nan

# === 3. 轉換格式與儲存 ===
# 將字典轉為 DataFrame
final_df = pd.DataFrame(list(matrix_data.values()))

# 整理欄位順序
column_order = ["Cluster", "Sinusitis β", "Allergic rhinitis β", "URI β", "Influenza β"]
final_df = final_df[column_order]

output_path = os.path.join(output_folder, "Table_S3.csv")
final_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"\n✨ Supplementary Table S3 已生成！")
print("-" * 30)
print(final_df.to_string(index=False))