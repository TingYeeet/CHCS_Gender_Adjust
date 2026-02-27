import pandas as pd
import numpy as np
import os
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

# === 參數設定 ===
data_path = "../3-2_gender_adjust+pm25_region"
output_path = "./output/"
os.makedirs(output_path, exist_ok=True)

# 疾病映射 (與 CSV 檔名對應)
TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

def get_adjusted_r2(y_true, y_pred, n, k):
    """計算 Adjusted R2"""
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)

def find_slope_midpoint_thresholds(x_dense, slope_values, fallback_ratio=0.2):
    """(保留您提供的邏輯) 使用斜率區間中位法找出兩個門檻"""
    s_max = np.max(slope_values)
    s_min = np.min(slope_values)
    s_cutoff = (s_max + s_min) / 2
    
    diff = slope_values - s_cutoff
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    
    boundary_margin = len(x_dense) // 20
    crossing_indices = crossing_indices[(crossing_indices > boundary_margin) & (crossing_indices < len(x_dense) - boundary_margin)]
    
    if len(crossing_indices) >= 2:
        return x_dense[crossing_indices[0]], x_dense[crossing_indices[-1]]
    
    # 備用邏輯
    s_cutoff_fb = s_min + fallback_ratio * (s_max - s_min)
    diff = slope_values - s_cutoff_fb
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    crossing_indices = crossing_indices[(crossing_indices > boundary_margin) & (crossing_indices < len(x_dense) - boundary_margin)]
    
    if len(crossing_indices) >= 2:
        return x_dense[crossing_indices[0]], x_dense[crossing_indices[-1]]
    elif len(crossing_indices) == 1:
        return x_dense[crossing_indices[0]], None
    return None, None

def analyze_full_stats(df, outcome_name):
    """執行線性與三次回歸分析並提取統計量"""
    df.columns = [c.lower() for c in df.columns]
    x = df['pm2.5'].values
    y = df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    
    if n < 10: return None

    # 1. 線性回歸 (Linear)
    lin_coeffs = np.polyfit(x, y, 1)
    y_pred_lin = np.poly1d(lin_coeffs)(x)
    adj_r2_lin = get_adjusted_r2(y, y_pred_lin, n, k=1)

    # 2. 三次回歸 (Cubic)
    cub_coeffs = np.polyfit(x, y, 3)
    a, b, c, d = cub_coeffs
    y_pred_cub = np.poly1d(cub_coeffs)(x)
    adj_r2_cub = get_adjusted_r2(y, y_pred_cub, n, k=3)

    # 3. 門檻值分析
    x_dense = np.linspace(x.min(), x.max(), 1000)
    slope_values = 3*a*x_dense**2 + 2*b*x_dense + c
    t1, t2 = find_slope_midpoint_thresholds(x_dense, slope_values)

    return {
        'Outcome': outcome_name,
        'Linear Adjusted R²': round(adj_r2_lin, 4),
        'Cubic Adjusted R²': round(adj_r2_cub, 4),
        'ΔR²': round(adj_r2_cub - adj_r2_lin, 4),
        'Lower threshold (µg/m³)': round(t1, 2) if t1 else "-",
        'Upper threshold (µg/m³)': round(t2, 2) if t2 else "-"
    }

# === 執行分析 ===
results = []
pooled_dfs = []

# A. 個別疾病分析
for outcome, filename in TARGET_DISEASES.items():
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        pooled_dfs.append(df)
        res = analyze_full_stats(df, outcome)
        if res: results.append(res)

# B. Pooled 分析
if pooled_dfs:
    df_all = pd.concat(pooled_dfs, ignore_index=True)
    res_pooled = analyze_full_stats(df_all, "Overall upper airway diseases (pooled)")
    if res_pooled: results.insert(0, res_pooled)

# === 輸出 CSV ===
final_df = pd.DataFrame(results)
# 確保排序與要求一致
order = ["Overall upper airway diseases (pooled)", "Acute sinusitis", "Allergic rhinitis", "Upper respiratory infection (URI)", "Influenza"]
final_df['sort'] = final_df['Outcome'].map({name: i for i, name in enumerate(order)})
final_df = final_df.sort_values('sort').drop('sort', axis=1)

output_file = os.path.join(output_path, "Table4.csv")
final_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"✅ 分析完成！檔案已儲存至: {output_file}")
print(final_df.to_string(index=False))